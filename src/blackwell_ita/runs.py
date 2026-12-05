"""The experiment runs: which gold model stands in for the participants and
which proxies select, with where each run keeps its files on the hub, and
the Slurm jobs that run them.

Every run shares the human data under ``habermas.DATA_PREFIX``. Its gold
checkpoint (in the model repository), its score files and its result tables
(in the dataset repository) live under ``artifacts_prefix``, its proxy
checkpoints under ``proxy_prefix``. The README's Sulis section explains each
model's placement and memory on a node of three 40 GB A100s.
"""

from dataclasses import dataclass

from blackwell_ita.training import RewardModelConfiguration


@dataclass(frozen=True)
class ExperimentRun:
    """A gold model, the proxies trained on its labels and their hub prefixes."""

    name: str
    gold: RewardModelConfiguration
    proxies: dict[str, RewardModelConfiguration]
    artifacts_prefix: str
    proxy_prefix: str
    # The proxy that selects in the pool-size and targeting grids
    main_proxy: str


# A fully fine-tuned 4B model sharded over a node's three GPUs
FOUR_BILLION_PLACEMENT = {"strategy": "fsdp", "gpu_count": 3, "micro_batch_size": 2}
# A fully fine-tuned 1B model on one GPU
ONE_BILLION_PLACEMENT = {"strategy": "single_gpu", "micro_batch_size": 4}


def full_fine_tune_proxies(
    name_stem: str, encoder_name: str, learning_rate: float, placement: dict
) -> dict[str, RewardModelConfiguration]:
    """A Bradley-Terry and a pairwise proxy, each fully fine-tuned for one epoch."""
    return {
        f"{name_stem}_{model_type}": RewardModelConfiguration(
            name=f"{name_stem}_{model_type}",
            model_type=model_type,
            encoder_name=encoder_name,
            lora_rank=None,
            learning_rate=learning_rate,
            max_epochs=1,
            **placement,
        )
        for model_type in ["bradley_terry", "pairwise"]
    }


# The original setup. Its prefixes predate named runs and are kept so its
# files already on the hub stay usable
GEMMA_RUN = ExperimentRun(
    name="gemma",
    gold=RewardModelConfiguration(
        name="gemma4_31b_pairwise_lora",
        model_type="pairwise",
        encoder_name="google/gemma-4-31B-it",
        lora_rank=16,
        learning_rate=1e-4,
        batch_size=8,
        strategy="model_parallel",
        gpu_count=3,
        micro_batch_size=1,
        scoring_batch_size=8,
        # LoRA state is ~2 GB and a step takes seconds, so save it often
        state_save_interval_steps=100,
    ),
    proxies=full_fine_tune_proxies(
        "qwen3_4b",
        "Qwen/Qwen3-4B-Instruct-2507",
        learning_rate=5e-6,
        placement=FOUR_BILLION_PLACEMENT,
    ),
    artifacts_prefix="habermas-gold",
    proxy_prefix="habermas-selector",
    main_proxy="qwen3_4b_bradley_terry",
)
# A smaller gold, fully fine-tuned like the first run's proxies, selected
# for by 1B proxies. A 1B model takes a somewhat larger learning rate
QWEN_RUN = ExperimentRun(
    name="qwen",
    gold=RewardModelConfiguration(
        name="qwen3_4b_pairwise_gold",
        model_type="pairwise",
        encoder_name="Qwen/Qwen3-4B-Instruct-2507",
        lora_rank=None,
        learning_rate=5e-6,
        max_epochs=1,
        **FOUR_BILLION_PLACEMENT,
    ),
    proxies=full_fine_tune_proxies(
        "llama3_1b",
        "meta-llama/Llama-3.2-1B-Instruct",
        learning_rate=1e-5,
        placement=ONE_BILLION_PLACEMENT,
    ),
    artifacts_prefix="habermas-qwen-gold",
    proxy_prefix="habermas-qwen-selector",
    main_proxy="llama3_1b_bradley_terry",
)
RUNS = {run.name: run for run in [GEMMA_RUN, QWEN_RUN]}

CONFIGURATIONS = {
    configuration.name: configuration
    for run in RUNS.values()
    for configuration in [run.gold, *run.proxies.values()]
}
# Wall-clock limits. The gpu partition allows 48 hours, gpu-devel one
TRAIN_HOURS = 48
SCORE_HOURS = 24
RESULTS_HOURS = 8
SMOKE_HOURS = 1


@dataclass(frozen=True)
class StageJob:
    """One Slurm job: a ``blackwell-ita`` command and what it needs.

    ``kind`` is ``gpu``, ``cpu`` or ``smoke``. ``after`` names the jobs that
    must succeed first.
    """

    name: str
    kind: str
    gpus: int
    processes: int
    hours: int
    after: tuple[str, ...]
    arguments: tuple[str, ...]

    def line(self) -> str:
        """The job as one line, for ``slurm/submit.sh``."""
        return " ".join(
            [
                self.name,
                ",".join(self.after) or "-",
                self.kind,
                str(self.gpus),
                str(self.processes),
                f"{self.hours}:00:00",
                *self.arguments,
            ]
        )


def gpu_job(
    name: str,
    configuration: RewardModelConfiguration,
    training: bool,
    after: tuple[str, ...],
    *arguments: str,
) -> StageJob:
    """A job training on the GPUs and processes ``configuration`` asks for, or
    scoring with it in one process. Only a model-parallel model needs more
    than one GPU to score."""
    multiple_gpus = training or configuration.strategy == "model_parallel"
    return StageJob(
        name=name,
        kind="gpu",
        gpus=configuration.gpu_count if multiple_gpus else 1,
        processes=configuration.processes if training else 1,
        hours=TRAIN_HOURS if training else SCORE_HOURS,
        after=after,
        arguments=arguments,
    )


def stage_jobs(run: ExperimentRun) -> list[StageJob]:
    """The run's stages after ``data``, in an order that satisfies ``after``."""
    run_argument = ("--run", run.name)
    gold_splits = ("--split", "test", "validation", "train")
    jobs = [
        gpu_job("train-gold", run.gold, True, (), "train-gold", *run_argument),
        # The proxies train on the gold's train and validation scores; only
        # the results need the paper split's, so it scores alongside them
        gpu_job(
            "score-gold",
            run.gold,
            False,
            ("train-gold",),
            "score-gold",
            *run_argument,
            *gold_splits,
        ),
        gpu_job(
            "score-gold-paper",
            run.gold,
            False,
            ("train-gold",),
            "score-gold",
            *run_argument,
            "--split",
            "paper",
        ),
    ]
    for name, proxy in run.proxies.items():
        proxy_arguments = (*run_argument, "--proxy", name)
        jobs += [
            gpu_job(
                f"train-{name}",
                proxy,
                True,
                ("score-gold",),
                "train-proxy",
                *proxy_arguments,
            ),
            gpu_job(
                f"score-{name}",
                proxy,
                False,
                (f"train-{name}",),
                "score-proxy",
                *proxy_arguments,
            ),
        ]
    jobs.append(
        StageJob(
            name="results",
            kind="cpu",
            gpus=0,
            processes=1,
            hours=RESULTS_HOURS,
            after=("score-gold-paper", *(f"score-{name}" for name in run.proxies)),
            arguments=("results", *run_argument),
        )
    )
    return jobs


def smoke_jobs() -> list[StageJob]:
    """One smoke job per configuration of every run, each on its own GPUs."""
    return [
        StageJob(
            name=f"smoke-{configuration.name}",
            kind="smoke",
            gpus=configuration.gpu_count,
            processes=configuration.processes,
            hours=SMOKE_HOURS,
            after=(),
            arguments=("smoke", configuration.name),
        )
        for configuration in CONFIGURATIONS.values()
    ]
