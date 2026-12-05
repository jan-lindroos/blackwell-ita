"""The pipeline's stages. Each reads earlier stages' outputs from the hub,
skips work whose own output is already there, and uploads what it makes.

Each output records the identities of the models it came from (see ``hub``),
and one from other models is rebuilt, so retraining a model rebuilds
everything downstream of it.
"""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from blackwell_ita.batches import PreferencePairDataset, evaluation_loader
from blackwell_ita.distributed import placement_for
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


def read_data(filename: str) -> pd.DataFrame:
    """One of the shared human data tables the ``data`` stage makes."""
    if not hub_file_exists(ARTIFACTS_REPOSITORY, filename, DATA_PREFIX):
        raise MissingInputError(
            f"{DATA_PREFIX}/{filename} is not on the hub yet,"
            " run `blackwell-ita data` first"
        )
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
    tensors, recorded = download_tensors(filename, prefix)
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
                for configuration in [run.gold, *run.proxies.values()]
            }
        ),
        {
            ARTIFACTS_REPOSITORY: sorted(
                {DATA_PREFIX} | {run.artifacts_prefix for run in runs}
            ),
            REWARD_MODELS_REPOSITORY: sorted(
                prefix
                for run in runs
                for prefix in [run.artifacts_prefix, run.proxy_prefix]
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
    return model_identity(
        run.gold, run.artifacts_prefix, {}, f"train-gold --run {run.name}"
    )


def proxy_identity(run: ExperimentRun, proxy_name: str, gold: str) -> str:
    return model_identity(
        run.proxies[proxy_name],
        run.proxy_prefix,
        {run.gold.name: gold},
        f"train-proxy --run {run.name} --proxy {proxy_name}",
    )


def train_gold(run: ExperimentRun) -> pd.DataFrame:
    """Train the run's gold on human rankings, returning its metrics."""
    rankings = read_data("rankings.parquet")
    # The paper questions stay out of the gold's training and early stopping
    human_pairs = habermas_pairs(rankings[rankings["split"] != "paper"])  # pyright: ignore[reportArgumentType]
    return ensure_trained(run.gold, human_pairs, run.artifacts_prefix, {})


def checkpoint_scorer(
    configuration: RewardModelConfiguration, prefix: str, identity: str
) -> Callable[..., Any]:
    """``score(score_one, **inputs)`` calls ``score_one`` with the trained
    model, its device, its scoring batch size and ``inputs``. The checkpoint
    loads on first use, so a fully scored stage never loads it."""
    placement = placement_for(configuration.strategy, training=False)

    @functools.cache
    def load() -> RewardModel:
        return load_trained(configuration, prefix, placement, identity)

    def score(score_one: Callable[..., Any], **inputs: Any) -> Any:
        return score_one(
            load(),
            device=placement.device,
            batch_size=configuration.scoring_batch_size,
            **inputs,
        )

    return score


def score_gold(run: ExperimentRun, splits: list[str]) -> pd.Series:
    """The gold's participant tensors per split, its win rates against the
    deliberation winners and, with the paper split, its paper metrics.

    Returns the scored pool count per file.
    """
    pool_inputs = scoring_inputs(
        read_data("groups.parquet"), read_data("candidates.parquet")
    )
    provenance = {run.gold.name: gold_identity(run)}
    score = checkpoint_scorer(run.gold, run.artifacts_prefix, provenance[run.gold.name])
    scored_counts = {}
    for split_name in splits:
        filename = f"gold_{split_name}.npz"
        scored_counts[filename] = len(
            score_with_resume(
                filename,
                run.artifacts_prefix,
                pool_inputs[split_name],
                lambda inputs: score(participant_preference_tensor, **inputs),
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
            score_with_resume(
                filename,
                run.artifacts_prefix,
                winner_inputs,
                lambda inputs: score(participant_winner_rates, **inputs),
                provenance,
            )
        )
    if "paper" in splits:
        rankings = read_data("rankings.parquet")

        def paper_metrics(model, device, batch_size) -> pd.DataFrame:
            """The gold against human rankings of the paper questions, which
            it never saw."""
            paper_pairs = PreferencePairDataset(
                habermas_pairs(rankings[rankings["split"] == "paper"]),  # pyright: ignore[reportArgumentType]
                augment_presentation_order=False,
            )
            metrics = evaluate(
                model, evaluation_loader(paper_pairs, batch_size), device
            )
            return pd.DataFrame([{"split": "paper"} | metrics])

        ensure_hub_dataframe(
            ARTIFACTS_REPOSITORY,
            "gold_paper_metrics.parquet",
            run.artifacts_prefix,
            lambda: score(paper_metrics),
            provenance,
        )
    return pd.Series(scored_counts, name="scored_pools")


def train_proxy(run: ExperimentRun, proxy_name: str) -> pd.DataFrame:
    """Train one of the run's proxies on its gold's labels, returning its metrics."""
    groups = read_data("groups.parquet")
    # The proxies only ever see gold labels on generated pools, never the paper split's
    training_groups: pd.DataFrame = groups[groups["split"] != "paper"]  # pyright: ignore[reportAssignmentType]
    provenance = {run.gold.name: gold_identity(run)}
    gold_tensors = {}
    for split_name, split_groups in training_groups.groupby("split"):
        gold_tensors |= read_complete_tensors(
            f"gold_{split_name}.npz",
            run.artifacts_prefix,
            split_groups["question_id"].tolist(),
            f"score-gold --run {run.name} --split {split_name}",
            provenance,
        )
    proxy_pairs = gold_pairs(
        training_groups, read_data("candidates.parquet"), gold_tensors
    )
    return ensure_trained(
        run.proxies[proxy_name], proxy_pairs, run.proxy_prefix, provenance
    )


def score_proxy(run: ExperimentRun, proxy_name: str, splits: list[str]) -> pd.Series:
    """One proxy's participant tensors per split. Returns the scored pool count per file."""
    pool_inputs = scoring_inputs(
        read_data("groups.parquet"), read_data("candidates.parquet")
    )
    identity = proxy_identity(run, proxy_name, gold_identity(run))
    score = checkpoint_scorer(run.proxies[proxy_name], run.proxy_prefix, identity)
    scored_counts = {}
    for split_name in splits:
        filename = f"proxy_{split_name}_{proxy_name}.npz"
        scored_counts[filename] = len(
            score_with_resume(
                filename,
                run.artifacts_prefix,
                pool_inputs[split_name],
                lambda inputs: score(participant_preference_tensor, **inputs),
                {proxy_name: identity},
            )
        )
    return pd.Series(scored_counts, name="scored_pools")


def result_tables(run: ExperimentRun, split_name: str) -> dict[str, pd.DataFrame]:
    """Every result table for one split, each uploaded under the run's
    artifacts prefix.

    The pool-size and targeting grids select with the run's main proxy. They
    take longest, so a grid already on the hub is read rather than recomputed.
    """
    groups = read_data("groups.parquet")
    candidates = read_data("candidates.parquet")
    split_groups = groups[groups["split"] == split_name]
    question_ids = split_groups["question_id"].tolist()
    gold = gold_identity(run)
    provenance = {run.gold.name: gold} | {
        name: proxy_identity(run, name, gold) for name in run.proxies
    }
    gold_tensors = read_complete_tensors(
        f"gold_{split_name}.npz",
        run.artifacts_prefix,
        question_ids,
        f"score-gold --run {run.name} --split {split_name}",
        {run.gold.name: gold},
    )
    # The gold also selects, as a reference
    proxy_tensors = {"gold": gold_tensors} | {
        name: read_complete_tensors(
            f"proxy_{split_name}_{name}.npz",
            run.artifacts_prefix,
            question_ids,
            f"score-proxy --run {run.name} --proxy {name} --split {split_name}",
            {name: provenance[name]},
        )
        for name in run.proxies
    }
    bradley_terry = {"gold": False} | {
        name: configuration.model_type == "bradley_terry"
        for name, configuration in run.proxies.items()
    }
    # Groups with a participant who wrote no opinion stay out of every result
    evaluation_groups = complete_groups(split_groups)  # pyright: ignore[reportArgumentType]
    candidate_kinds = {
        str(question_id): pool["candidate_kind"].to_numpy()
        for question_id, pool in candidates.sort_values("sample_index").groupby(
            "question_id"
        )
    }
    gold_metrics = read_hub_dataframe(
        REWARD_MODELS_REPOSITORY, run.gold.metrics_filename, run.artifacts_prefix
    )
    if hub_file_exists(
        ARTIFACTS_REPOSITORY, "gold_paper_metrics.parquet", run.artifacts_prefix
    ):
        paper_metrics = read_hub_dataframe(
            ARTIFACTS_REPOSITORY, "gold_paper_metrics.parquet", run.artifacts_prefix
        )
        if is_current(recorded_provenance(paper_metrics), {run.gold.name: gold}):
            gold_metrics = pd.concat([gold_metrics, paper_metrics], ignore_index=True)
    proxy_quality = pd.DataFrame(
        [
            {
                "proxy": name,
                "question_id": question_id,
                "model_error": model_error(
                    tensors[question_id], gold_tensors[question_id]
                ).max(),
                "accuracy": accuracy(tensors[question_id], gold_tensors[question_id]),
            }
            for name, tensors in proxy_tensors.items()
            if name != "gold"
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
                name,
                WHOLE_GROUP,
                bradley_terry[name],
                MAIN_METHODS,
            )
            for name, tensors in proxy_tensors.items()
        ],
        ignore_index=True,
    )
    tables = {
        "gold_metrics": gold_metrics,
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
            f"{table_name}_{split_name}.parquet",
            table,
            run.artifacts_prefix,
            provenance,
        )
    grid_arguments = (
        evaluation_groups,
        proxy_tensors[run.main_proxy],
        gold_tensors,
        candidate_kinds,
    )
    grid_provenance = {
        name: provenance[name] for name in [run.gold.name, run.main_proxy]
    }
    tables["pool_sizes"] = ensure_hub_dataframe(
        ARTIFACTS_REPOSITORY,
        f"pool_sizes_{split_name}_{run.main_proxy}.parquet",
        run.artifacts_prefix,
        lambda: pool_size_results(
            *grid_arguments, POOL_SIZES, SUBSET_COUNT, bradley_terry[run.main_proxy]
        ),
        grid_provenance,
    )
    tables["targeting"] = ensure_hub_dataframe(
        ARTIFACTS_REPOSITORY,
        f"targeting_{split_name}_{run.main_proxy}.parquet",
        run.artifacts_prefix,
        lambda: targeting_results(
            *grid_arguments,
            TARGETING_LEVELS,
            SUBSET_COUNT,
            bradley_terry[run.main_proxy],
        ),
        grid_provenance,
    )
    return tables


def interval_grid(summary: pd.DataFrame, row_columns: list[str]) -> pd.DataFrame:
    """A bootstrap summary as "mean [low, high]" text, one column per welfare."""
    text = [
        f"{value:.3f} [{low:.3f}, {high:.3f}]"
        for value, low, high in zip(
            summary["value"],
            summary["interval_low"],
            summary["interval_high"],
            strict=True,
        )
    ]
    return summary.assign(text=text).pivot_table(
        index=row_columns, columns="welfare", values="text", aggfunc="first", sort=False
    )


def results_summary(tables: dict[str, pd.DataFrame], grid_proxy: str) -> str:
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
        f"Mean welfare by pool size, {grid_proxy} selecting": tables["pool_sizes"]
        .groupby(["pool_size", "method"], sort=False)[welfare_columns]
        .mean(),
        f"Mean welfare by candidate targeting, {grid_proxy} selecting": tables[
            "targeting"
        ]
        .groupby(["level", "method"], sort=False)[welfare_columns]
        .mean(),
    }
    with pd.option_context("display.precision", 3, "display.width", 200):
        return "\n\n".join(
            f"## {title}\n\n{table.to_string()}" for title, table in sections.items()
        )
