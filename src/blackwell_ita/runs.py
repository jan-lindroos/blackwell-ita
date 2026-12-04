"""The experiment runs: which gold model stands in for the participants and
which proxies select, with where each run keeps its files on the hub.

Every run shares the human data under ``habermas.DATA_PREFIX``. Its gold
checkpoint, its score files and its result tables live under ``gold_prefix``
(in the model and dataset repositories respectively), its proxy checkpoints
under ``selector_prefix``.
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


def full_fine_tune_proxies(
    name_stem: str, encoder_name: str, learning_rate: float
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
    ),
    proxies=full_fine_tune_proxies(
        "qwen3_4b", "Qwen/Qwen3-4B-Instruct-2507", learning_rate=5e-6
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
    ),
    proxies=full_fine_tune_proxies(
        "llama3_1b", "meta-llama/Llama-3.2-1B-Instruct", learning_rate=1e-5
    ),
    gold_prefix="habermas-qwen-gold",
    selector_prefix="habermas-qwen-selector",
    main_proxy="llama3_1b_bradley_terry",
)
RUNS = {run.name: run for run in [GEMMA_RUN, QWEN_RUN]}
