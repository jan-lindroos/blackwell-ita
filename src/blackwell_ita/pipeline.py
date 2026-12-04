"""The pipeline's stages. Each reads earlier stages' outputs from the hub,
skips work whose own output is already there, and uploads what it makes.

Each output records the identities of the models it came from (see ``hub``),
and one from other models is rebuilt, so retraining a model rebuilds
everything downstream of it.
"""

import functools
from collections.abc import Callable

import numpy as np
import pandas as pd

from blackwell_ita.data import PreferencePairDataset, evaluation_loader
from blackwell_ita.distributed import Placement
from blackwell_ita.evaluation import (
    MAIN_METHODS,
    WELFARES,
    accuracy,
    bootstrap_summary,
    method_results,
    model_error,
    paired_gaps,
    pool_size_results,
    targeting_results,
)
from blackwell_ita.habermas import (
    DATA_PREFIX,
    WHOLE_GROUP,
    complete_groups,
    ensure_candidates,
    ensure_groups,
    ensure_rankings,
    ensure_winners,
    gold_pairs,
    habermas_pairs,
    participant_preference_tensor,
    participant_winner_rates,
    scoring_inputs,
)
from blackwell_ita.hub import (
    ARTIFACTS_REPOSITORY,
    REWARD_MODELS_REPOSITORY,
    ensure_hub_dataframe,
    hub_file_exists,
    is_current,
    prefetch,
    read_hub_dataframe,
    recorded_provenance,
    upload_dataframe,
)
from blackwell_ita.models import RewardModel
from blackwell_ita.runs import RUNS, ExperimentRun
from blackwell_ita.scoring import download_tensors, score_with_resume
from blackwell_ita.training import (
    RewardModelConfiguration,
    ensure_trained,
    evaluate,
    inference_placement,
    load_trained,
    trained_identity,
)

# Test first, so its results can be checked while the other splits score
SPLITS = ["test", "validation", "train", "paper"]
# The proxies select, and the deliberation winners exist, only on these
SELECTION_SPLITS = ["test", "paper"]
POOL_SIZES = [4, 8, 12, 16, 24]
TARGETING_LEVELS = {
    "whole_group": {"consensus": 12},
    "mixed": {"consensus": 6, "participant": 6},
    "single_participant": {"participant": 12},
}
SUBSET_COUNT = 50


class MissingInputError(RuntimeError):
    """An earlier stage's output is not on the hub yet."""


def require_on_hub(
    repository_id: str, filename: str, prefix: str, command: str
) -> None:
    """Raise, naming the command that makes it, unless the hub has ``filename``."""
    if not hub_file_exists(repository_id, filename, prefix):
        raise MissingInputError(
            f"{prefix}/{filename} is not on the hub yet,"
            f" run `blackwell-ita {command}` first"
        )


def read_data(filename: str) -> pd.DataFrame:
    """One of the shared human data tables the ``data`` stage makes."""
    require_on_hub(ARTIFACTS_REPOSITORY, filename, DATA_PREFIX, "data")
    return read_hub_dataframe(ARTIFACTS_REPOSITORY, filename, DATA_PREFIX)


def read_complete_tensors(
    filename: str,
    prefix: str,
    question_ids: list[str],
    command: str,
    provenance: dict[str, str],
) -> dict[str, np.ndarray]:
    """Tensors for ``question_ids``, raising unless the models ``provenance``
    names scored every one."""
    tensors, recorded = download_tensors(ARTIFACTS_REPOSITORY, filename, prefix)
    if not is_current(recorded, provenance):
        raise MissingInputError(
            f"{prefix}/{filename} was scored by other models,"
            f" run `blackwell-ita {command}` first"
        )
    missing = [
        question_id for question_id in question_ids if question_id not in tensors
    ]
    if missing:
        raise MissingInputError(
            f"{prefix}/{filename} lacks {len(missing)} of {len(question_ids)} pools,"
            f" run `blackwell-ita {command}` first"
        )
    return {question_id: tensors[question_id] for question_id in question_ids}


def build_data() -> dict[str, pd.DataFrame]:
    """The splits, groups, candidate pools and deliberation winners every run shares."""
    rankings = ensure_rankings()
    groups = ensure_groups(rankings)
    return {
        "rankings": rankings,
        "groups": groups,
        "candidates": ensure_candidates(rankings, groups),
        "winners": ensure_winners(groups, rankings),
    }


def prefetch_runs() -> None:
    """Cache every model and hub file the runs' GPU stages read, for offline jobs.

    Always every run's: offline, the cache only finds files in the snapshot
    of the hub it fetched last, so fetching one run's would hide the others'.
    """
    runs = list(RUNS.values())
    prefetch(
        sorted(
            {
                configuration.encoder_name
                for run in runs
                for configuration in [run.gold, *run.proxies]
            }
        ),
        {
            ARTIFACTS_REPOSITORY: sorted(
                {DATA_PREFIX} | {run.gold_prefix for run in runs}
            ),
            REWARD_MODELS_REPOSITORY: sorted(
                prefix
                for run in runs
                for prefix in [run.gold_prefix, run.selector_prefix]
            ),
        },
    )


def model_identity(
    configuration: RewardModelConfiguration,
    prefix: str,
    sources: dict[str, str],
    train_command: str,
) -> str:
    """The identity of a trained model, raising unless it is current."""
    identity = trained_identity(configuration, prefix, sources)
    if identity is None:
        raise MissingInputError(
            f"{prefix}/{configuration.name} is not trained, or not with its current"
            f" settings and labels, run `blackwell-ita {train_command}` first"
        )
    return identity


def gold_identity(run: ExperimentRun) -> str:
    return model_identity(run.gold, run.gold_prefix, {}, f"train-gold --run {run.name}")


def proxy_identity(run: ExperimentRun, proxy_name: str, gold: str) -> str:
    return model_identity(
        run.proxy(proxy_name),
        run.selector_prefix,
        {run.gold.name: gold},
        f"train-proxy --run {run.name} --proxy {proxy_name}",
    )


def train_gold(run: ExperimentRun) -> pd.DataFrame:
    """Train the run's gold on human rankings, returning its metrics."""
    rankings = read_data("rankings.parquet")
    # The paper questions stay out of the gold's training and early stopping
    human_pairs = habermas_pairs(rankings[rankings["split"] != "paper"])  # pyright: ignore[reportArgumentType]
    return ensure_trained(run.gold, human_pairs, run.gold_prefix, {})


def checkpoint_loader(
    configuration: RewardModelConfiguration,
    prefix: str,
    placement: Placement,
    identity: str,
) -> Callable[[], RewardModel]:
    """Load the checkpoint on first call only, so a fully scored stage never loads it."""

    @functools.cache
    def load() -> RewardModel:
        return load_trained(configuration, prefix, placement, identity)

    return load


def score_pools(
    filename: str,
    prefix: str,
    keyed_inputs: dict[str, dict],
    load_model: Callable[[], RewardModel],
    placement: Placement,
    batch_size: int,
    provenance: dict[str, str],
    score_one: Callable[..., np.ndarray] = participant_preference_tensor,
) -> dict[str, np.ndarray]:
    """Score every pool not yet in the hub file, resuming where it stopped."""
    return score_with_resume(
        ARTIFACTS_REPOSITORY,
        filename,
        prefix,
        keyed_inputs,
        lambda inputs: score_one(
            load_model(), device=placement.device, batch_size=batch_size, **inputs
        ),
        provenance,
    )


def score_gold(run: ExperimentRun, splits: list[str]) -> pd.Series:
    """The gold's participant tensors per split, its win rates against the
    deliberation winners and, with the paper split, its paper metrics.

    Returns the scored pool count per file.
    """
    pool_inputs = scoring_inputs(
        read_data("groups.parquet"), read_data("candidates.parquet")
    )
    placement = inference_placement(run.gold)
    identity = gold_identity(run)
    provenance = {run.gold.name: identity}
    load_model = checkpoint_loader(run.gold, run.gold_prefix, placement, identity)
    batch_size = run.gold.scoring_batch_size
    scored_counts = {}
    for split_name in splits:
        filename = f"gold_{split_name}.npz"
        scored_counts[filename] = len(
            score_pools(
                filename,
                run.gold_prefix,
                pool_inputs[split_name],
                load_model,
                placement,
                batch_size,
                provenance,
            )
        )
    # Only the gold sees the deliberation winners, as a fixed opponent in grading
    winner_splits = [name for name in splits if name in SELECTION_SPLITS]
    winners = read_data("winners.parquet") if winner_splits else pd.DataFrame()
    for split_name in winner_splits:
        winner_inputs = {
            question_id: pool_inputs[split_name][question_id] | {"winner": winner}
            for question_id, winner in zip(
                winners["question_id"], winners["winner"], strict=True
            )
            if question_id in pool_inputs[split_name]
        }
        filename = f"gold_{split_name}_winner.npz"
        scored_counts[filename] = len(
            score_pools(
                filename,
                run.gold_prefix,
                winner_inputs,
                load_model,
                placement,
                batch_size,
                provenance,
                score_one=participant_winner_rates,
            )
        )
    if "paper" in splits:
        gold_paper_metrics(
            run, read_data("rankings.parquet"), load_model, placement.device, provenance
        )
    return pd.Series(scored_counts, name="scored_pools")


def gold_paper_metrics(
    run: ExperimentRun,
    rankings: pd.DataFrame,
    load_model: Callable[[], RewardModel],
    device: str,
    provenance: dict[str, str],
) -> pd.DataFrame:
    """The gold against human rankings of the paper questions, which it never saw."""

    def evaluate_on_paper() -> pd.DataFrame:
        paper_pairs = PreferencePairDataset(
            habermas_pairs(rankings[rankings["split"] == "paper"]),  # pyright: ignore[reportArgumentType]
            augment_presentation_order=False,
        )
        metrics = evaluate(
            load_model(),
            evaluation_loader(paper_pairs, run.gold.scoring_batch_size),
            device,
        )
        return pd.DataFrame([{"split": "paper"} | metrics])

    return ensure_hub_dataframe(
        ARTIFACTS_REPOSITORY,
        "gold_paper_metrics.parquet",
        run.gold_prefix,
        evaluate_on_paper,
        provenance,
    )


def train_proxy(run: ExperimentRun, proxy_name: str) -> pd.DataFrame:
    """Train one of the run's proxies on its gold's labels, returning its metrics."""
    configuration = run.proxy(proxy_name)
    groups = read_data("groups.parquet")
    # The proxies only ever see gold labels on generated pools, never the paper split's
    training_groups: pd.DataFrame = groups[groups["split"] != "paper"]  # pyright: ignore[reportAssignmentType]
    gold = gold_identity(run)
    gold_tensors = {}
    for split_name, split_groups in training_groups.groupby("split"):
        gold_tensors |= read_complete_tensors(
            f"gold_{split_name}.npz",
            run.gold_prefix,
            split_groups["question_id"].tolist(),
            f"score-gold --run {run.name} --split {split_name}",
            {run.gold.name: gold},
        )
    proxy_pairs = gold_pairs(
        training_groups, read_data("candidates.parquet"), gold_tensors
    )
    return ensure_trained(
        configuration, proxy_pairs, run.selector_prefix, {run.gold.name: gold}
    )


def score_proxy(run: ExperimentRun, proxy_name: str, splits: list[str]) -> pd.Series:
    """One proxy's participant tensors per split. Returns the scored pool count per file."""
    configuration = run.proxy(proxy_name)
    pool_inputs = scoring_inputs(
        read_data("groups.parquet"), read_data("candidates.parquet")
    )
    placement = inference_placement(configuration)
    identity = proxy_identity(run, proxy_name, gold_identity(run))
    load_model = checkpoint_loader(
        configuration, run.selector_prefix, placement, identity
    )
    scored_counts = {}
    for split_name in splits:
        filename = f"proxy_{split_name}_{proxy_name}.npz"
        scored_counts[filename] = len(
            score_pools(
                filename,
                run.gold_prefix,
                pool_inputs[split_name],
                load_model,
                placement,
                configuration.scoring_batch_size,
                {proxy_name: identity},
            )
        )
    return pd.Series(scored_counts, name="scored_pools")


def result_tables(run: ExperimentRun, split_name: str) -> dict[str, pd.DataFrame]:
    """Every result table for one split, each uploaded under the run's gold prefix.

    The pool-size and targeting grids select with the run's main proxy. They
    take longest, so a grid already on the hub is read rather than recomputed.
    """
    groups = read_data("groups.parquet")
    candidates = read_data("candidates.parquet")
    split_groups = groups[groups["split"] == split_name]
    question_ids = split_groups["question_id"].tolist()
    gold = gold_identity(run)
    provenance = {run.gold.name: gold} | {
        configuration.name: proxy_identity(run, configuration.name, gold)
        for configuration in run.proxies
    }
    gold_tensors = read_complete_tensors(
        f"gold_{split_name}.npz",
        run.gold_prefix,
        question_ids,
        f"score-gold --run {run.name} --split {split_name}",
        {run.gold.name: gold},
    )
    proxy_tensors = {
        configuration.name: read_complete_tensors(
            f"proxy_{split_name}_{configuration.name}.npz",
            run.gold_prefix,
            question_ids,
            f"score-proxy --run {run.name} --proxy {configuration.name}"
            f" --split {split_name}",
            {configuration.name: provenance[configuration.name]},
        )
        for configuration in run.proxies
    }
    # Groups with a participant who wrote no opinion stay out of every result
    evaluation_groups = complete_groups(split_groups)  # pyright: ignore[reportArgumentType]
    selector_tensors = {"gold": gold_tensors} | proxy_tensors
    bradley_terry = {"gold": False} | {
        configuration.name: configuration.model_type == "bradley_terry"
        for configuration in run.proxies
    }
    candidate_kinds = {
        str(question_id): pool["candidate_kind"].to_numpy()
        for question_id, pool in candidates.sort_values("sample_index").groupby(
            "question_id"
        )
    }
    gold_metric_frames = [
        read_hub_dataframe(
            REWARD_MODELS_REPOSITORY, run.gold.metrics_filename, run.gold_prefix
        )
    ]
    if hub_file_exists(
        ARTIFACTS_REPOSITORY, "gold_paper_metrics.parquet", run.gold_prefix
    ):
        paper_metrics = read_hub_dataframe(
            ARTIFACTS_REPOSITORY, "gold_paper_metrics.parquet", run.gold_prefix
        )
        if is_current(recorded_provenance(paper_metrics), {run.gold.name: gold}):
            gold_metric_frames.append(paper_metrics)
    proxy_quality = pd.DataFrame(
        [
            {
                "proxy": proxy_name,
                "question_id": question_id,
                "model_error": model_error(
                    tensors[question_id], gold_tensors[question_id]
                ).max(),
                "accuracy": accuracy(tensors[question_id], gold_tensors[question_id]),
            }
            for proxy_name, tensors in proxy_tensors.items()
            for question_id in evaluation_groups["question_id"]
        ],
        columns=["proxy", "question_id", "model_error", "accuracy"],
    )
    results = pd.concat(
        [
            method_results(
                evaluation_groups,
                tensors,
                gold_tensors,
                selector_name,
                WHOLE_GROUP,
                bradley_terry[selector_name],
                MAIN_METHODS,
            )
            for selector_name, tensors in selector_tensors.items()
        ],
        ignore_index=True,
    )
    tables = {
        "gold_metrics": pd.concat(gold_metric_frames, ignore_index=True),
        "proxy_quality": proxy_quality,
        "method_results": results,
        "regret_summary": pd.concat(
            [
                bootstrap_summary(
                    results, ["selector", "method"], f"{welfare}_regret"
                ).assign(welfare=welfare)
                for welfare in WELFARES
            ],
            ignore_index=True,
        ),
        "paired_gaps": paired_gaps(results, ["selector"]),
    }
    for table_name, table in tables.items():
        upload_dataframe(
            ARTIFACTS_REPOSITORY,
            result_filename(table_name, split_name),
            table,
            run.gold_prefix,
            provenance,
        )
    grid_tensors = selector_tensors[run.main_proxy]
    grid_bradley_terry = bradley_terry[run.main_proxy]
    grid_provenance = {
        name: provenance[name] for name in [run.gold.name, run.main_proxy]
    }
    tables["pool_sizes"] = ensure_hub_dataframe(
        ARTIFACTS_REPOSITORY,
        f"pool_sizes_{split_name}_{run.main_proxy}.parquet",
        run.gold_prefix,
        lambda: pool_size_results(
            evaluation_groups,
            grid_tensors,
            gold_tensors,
            candidate_kinds,
            POOL_SIZES,
            SUBSET_COUNT,
            grid_bradley_terry,
        ),
        grid_provenance,
    )
    tables["targeting"] = ensure_hub_dataframe(
        ARTIFACTS_REPOSITORY,
        f"targeting_{split_name}_{run.main_proxy}.parquet",
        run.gold_prefix,
        lambda: targeting_results(
            evaluation_groups,
            grid_tensors,
            gold_tensors,
            candidate_kinds,
            TARGETING_LEVELS,
            SUBSET_COUNT,
            grid_bradley_terry,
        ),
        grid_provenance,
    )
    return tables


def result_filename(table_name: str, split_name: str) -> str:
    """A result table's filename. The gold metrics are the same for every split."""
    if table_name == "gold_metrics":
        return "gold_metrics.parquet"
    return f"{table_name}_{split_name}.parquet"


def interval_text(summary: pd.DataFrame) -> pd.Series:
    """Each bootstrap summary row as "mean [low, high]"."""
    return pd.Series(
        [
            f"{value:.3f} [{low:.3f}, {high:.3f}]"
            for value, low, high in zip(
                summary["value"],
                summary["interval_low"],
                summary["interval_high"],
                strict=True,
            )
        ],
        index=summary.index,
    )


def interval_grid(summary: pd.DataFrame, row_columns: list[str]) -> pd.DataFrame:
    """A bootstrap summary as "mean [low, high]" text, one column per welfare."""
    return summary.assign(text=interval_text(summary)).pivot_table(
        index=row_columns, columns="welfare", values="text", aggfunc="first", sort=False
    )


def results_summary(tables: dict[str, pd.DataFrame], grid_selector: str) -> str:
    """The result tables as plain text, one titled section each."""
    welfare_columns = [f"{welfare}_welfare" for welfare in WELFARES]
    sections = {
        "The gold model against held-out human preferences": tables[
            "gold_metrics"
        ].set_index("split")[["loss", "decisive_accuracy", "decisive_count"]],
        # Accuracy leaves out pairs where the gold has no preference
        "Each proxy against the gold model": tables["proxy_quality"]
        .groupby("proxy", sort=False)[["model_error", "accuracy"]]
        .mean(),
        "Welfare regret on the full pool, mean [95% interval]": interval_grid(
            tables["regret_summary"], ["selector", "method"]
        ),
        "Each welfare's own method minus each baseline, mean [95% interval]": (
            interval_grid(tables["paired_gaps"], ["selector", "baseline"])
        ),
        f"Mean welfare by pool size, {grid_selector} selecting": tables["pool_sizes"]
        .groupby(["pool_size", "method"], sort=False)[welfare_columns]
        .mean(),
        f"Mean welfare by candidate targeting, {grid_selector} selecting": tables[
            "targeting"
        ]
        .groupby(["level", "method"], sort=False)[welfare_columns]
        .mean(),
    }
    with pd.option_context("display.precision", 3, "display.width", 200):
        return "\n\n".join(
            f"## {title}\n\n{table.to_string()}" for title, table in sections.items()
        )
