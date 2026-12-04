"""The experiment runs: which gold model stands in for the participants and
which proxies select, with where each run keeps its files on the hub.

Every run shares the human data under ``habermas.DATA_PREFIX``. Its gold
checkpoint, its score files and its result tables live under ``gold_prefix``
(in the model and dataset repositories respectively), its proxy checkpoints
under ``selector_prefix``.

Memory on a Sulis A100 node, 3 GPUs of 40 GB, at 2048 tokens:

- Gemma 4 31B gold, LoRA: its ~62 GB of frozen bf16 weights fit no one GPU,
  so ``model_parallel`` splits the layers over all three, ~21 GB each. The
  LoRA adapters, their gradients and AdamW moments (fp32, 16 bytes a
  parameter) come to ~2 GB; with gradient checkpointing and one sequence a
  micro-batch the activations are a few GB. Eight micro-batches make the
  batch of 8. Simpler than sharding a frozen base with FSDP, at the cost
  of one GPU computing at a time. Scoring keeps the split, 8 sequences a
  batch. 4-bit QLoRA stays in reserve should the smoke job show otherwise.
- Qwen3-4B, fully fine-tuned: fp32 weights, gradients and two AdamW moments
  are 16 bytes x 4.0B = 64 GB, so ``fsdp`` shards them over three GPUs,
  ~21 GB each, and each layer is gathered in bf16 only while it computes.
  With checkpointing two sequences a micro-batch add a few GB, and AdamW's
  temporaries up to ~5 GB more: under ~32 GB. Two micro-batches on each of
  three GPUs make the batch of 12. Scoring runs on one GPU in bf16, ~8 GB.
- Llama-3.2-1B, fully fine-tuned: 16 bytes x 1.24B = 20 GB on one GPU, plus
  activations and AdamW temporaries, under ~28 GB. Three micro-batches of
  four make the batch of 12.

``blackwell-ita smoke`` measures each of these on the cluster.
"""

from dataclasses import dataclass

from blackwell_ita.training import RewardModelConfiguration


@dataclass(frozen=True)
class ExperimentRun:
    """A gold model, the proxies trained on its labels and their hub prefixes."""

    name: str
    gold: RewardModelConfiguration
    proxies: tuple[RewardModelConfiguration, ...]
    gold_prefix: str
    selector_prefix: str
    # The proxy that selects in the pool-size and targeting grids
    main_proxy: str

    def proxy(self, name: str) -> RewardModelConfiguration:
        """The proxy configuration called ``name``."""
        for configuration in self.proxies:
            if configuration.name == name:
                return configuration
        known_names = ", ".join(configuration.name for configuration in self.proxies)
        raise KeyError(f"run {self.name} has no proxy {name!r}, only {known_names}")


# A fully fine-tuned 4B model sharded over a node's three GPUs
FOUR_BILLION_PLACEMENT = {"sharding": "fsdp", "gpu_count": 3, "micro_batch_size": 2}
# A fully fine-tuned 1B model on one GPU
ONE_BILLION_PLACEMENT = {"sharding": "none", "gpu_count": 1, "micro_batch_size": 4}


def full_fine_tune_proxies(
    name_stem: str, encoder_name: str, learning_rate: float, placement: dict
) -> tuple[RewardModelConfiguration, ...]:
    """A Bradley-Terry and a pairwise proxy, each fully fine-tuned for one epoch."""
    return tuple(
        RewardModelConfiguration(
            name=f"{name_stem}_{model_type}",
            model_type=model_type,
            encoder_name=encoder_name,
            lora_rank=None,
            learning_rate=learning_rate,
            evaluation_interval_steps=1000,
            max_tokens=2048,
            max_epochs=1,
            **placement,
        )
        for model_type in ["bradley_terry", "pairwise"]
    )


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
        evaluation_interval_steps=1000,
        max_tokens=2048,
        batch_size=8,
        sharding="model_parallel",
        gpu_count=3,
        micro_batch_size=1,
        scoring_batch_size=8,
        # LoRA state is ~2 GB and a step takes seconds, so save it often
        checkpoint_interval_steps=100,
    ),
    proxies=full_fine_tune_proxies(
        "qwen3_4b",
        "Qwen/Qwen3-4B-Instruct-2507",
        learning_rate=5e-6,
        placement=FOUR_BILLION_PLACEMENT,
    ),
    gold_prefix="habermas-gold",
    selector_prefix="habermas-selector",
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
        evaluation_interval_steps=1000,
        max_tokens=2048,
        max_epochs=1,
        **FOUR_BILLION_PLACEMENT,
    ),
    proxies=full_fine_tune_proxies(
        "llama3_1b",
        "meta-llama/Llama-3.2-1B-Instruct",
        learning_rate=1e-5,
        placement=ONE_BILLION_PLACEMENT,
    ),
    gold_prefix="habermas-qwen-gold",
    selector_prefix="habermas-qwen-selector",
    main_proxy="llama3_1b_bradley_terry",
)
RUNS = {run.name: run for run in [GEMMA_RUN, QWEN_RUN]}

CONFIGURATIONS = {
    configuration.name: configuration
    for run in RUNS.values()
    for configuration in [run.gold, *run.proxies]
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


def scoring_gpus(configuration: RewardModelConfiguration) -> int:
    """Only a model-parallel model needs more than one GPU to score."""
    return configuration.gpu_count if configuration.sharding == "model_parallel" else 1


def stage_jobs(run: ExperimentRun) -> list[StageJob]:
    """The run's stages after ``data``, in an order that satisfies ``after``."""
    run_argument = ("--run", run.name)
    jobs = [
        StageJob(
            "train-gold",
            "gpu",
            run.gold.gpu_count,
            run.gold.processes,
            TRAIN_HOURS,
            (),
            ("train-gold", *run_argument),
        ),
        # The proxies train on the gold's train and validation scores; only
        # the results need the paper split's, so it scores alongside them
        StageJob(
            "score-gold",
            "gpu",
            scoring_gpus(run.gold),
            1,
            SCORE_HOURS,
            ("train-gold",),
            ("score-gold", *run_argument, "--split", "test", "validation", "train"),
        ),
        StageJob(
            "score-gold-paper",
            "gpu",
            scoring_gpus(run.gold),
            1,
            SCORE_HOURS,
            ("train-gold",),
            ("score-gold", *run_argument, "--split", "paper"),
        ),
    ]
    for proxy in run.proxies:
        proxy_arguments = (*run_argument, "--proxy", proxy.name)
        jobs += [
            StageJob(
                f"train-{proxy.name}",
                "gpu",
                proxy.gpu_count,
                proxy.processes,
                TRAIN_HOURS,
                ("score-gold",),
                ("train-proxy", *proxy_arguments),
            ),
            StageJob(
                f"score-{proxy.name}",
                "gpu",
                scoring_gpus(proxy),
                1,
                SCORE_HOURS,
                (f"train-{proxy.name}",),
                ("score-proxy", *proxy_arguments),
            ),
        ]
    jobs.append(
        StageJob(
            "results",
            "cpu",
            0,
            1,
            RESULTS_HOURS,
            ("score-gold-paper", *(f"score-{proxy.name}" for proxy in run.proxies)),
            ("results", *run_argument),
        )
    )
    return jobs


def smoke_jobs() -> list[StageJob]:
    """One smoke job per configuration of every run, each on its own GPUs."""
    return [
        StageJob(
            f"smoke-{configuration.name}",
            "smoke",
            configuration.gpu_count,
            configuration.processes,
            SMOKE_HOURS,
            (),
            ("smoke", configuration.name),
        )
        for configuration in CONFIGURATIONS.values()
    ]
