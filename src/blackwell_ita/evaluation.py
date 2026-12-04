"""Robust welfare and Blackwell regret of selection methods on a candidate pool.

Preference tensors have shape (group, candidate, candidate), entry [g, i, j]
being group g's probability of preferring candidate i to candidate j. The pool
is the response space, the reference policy is uniform over it and every pure
comparator is a pool candidate, so universal coverage is the pool size.
"""

import numpy as np
import pandas as pd

from blackwell_ita.scoring import preferences_to_rewards
from blackwell_ita.selection import (
    best_of_n,
    blackwell_winner,
    budgeted_nash_winner,
    geometric_mean,
    max_mean_win_rate,
    maximin,
    nash_shortfall,
    nash_target_winner,
    robust_nash_winner,
    scalarised_nash,
    uniform_policy,
)

WELFARES = ["egalitarian", "nash", "utilitarian"]
# The paper's utilitarian regret is the duality gap of the mixture game, twice the shortfall from 1/2
REGRET_SCALES = {"egalitarian": 1.0, "utilitarian": 2.0, "nash": 1.0}
# Each Blackwell target and the welfare index whose upper contour set it is
TARGET_WELFARES = {
    "orthant": "egalitarian",
    "half_space": "utilitarian",
    "nash": "nash",
}
METHOD_TARGETS = {
    "blackwell": "orthant",
    "scalarised_nash": "half_space",
    "blackwell_nash": "nash",
}
# The method that targets each welfare. Nash uses the paper's direct programme, which needs no level
WELFARE_METHODS = {
    "egalitarian": "blackwell",
    "nash": "robust_nash",
    "utilitarian": "scalarised_nash",
}
BASELINES = ["uniform", "max_mean_win_rate", "maximin", "best_of_n"]
MAIN_METHODS = BASELINES + list(WELFARE_METHODS.values())


def comparator_profiles(
    policy: np.ndarray, preference_tensor: np.ndarray
) -> np.ndarray:
    """Group win-rate vectors against each pure comparator, shape (comparator, group)."""
    return np.einsum("i,gij->jg", policy, preference_tensor)


def welfare_values(profiles: np.ndarray) -> dict[str, np.ndarray]:
    """The three welfare indices of each comparator's profile."""
    return {
        "egalitarian": profiles.min(axis=1),
        "utilitarian": profiles.mean(axis=1),
        "nash": geometric_mean(profiles, axis=1),
    }


def robust_welfare(
    policy: np.ndarray, preference_tensor: np.ndarray
) -> dict[str, float]:
    """Each welfare index against the comparator that minimises it."""
    values = welfare_values(comparator_profiles(policy, preference_tensor))
    return {name: float(index_values.min()) for name, index_values in values.items()}


def welfare_optima(preference_tensor: np.ndarray) -> dict[str, float]:
    """The best robust welfare any policy attains, one Blackwell winner per index."""
    return {
        "egalitarian": robust_welfare(
            blackwell_winner(preference_tensor), preference_tensor
        )["egalitarian"],
        "utilitarian": robust_welfare(
            scalarised_nash(preference_tensor), preference_tensor
        )["utilitarian"],
        "nash": robust_welfare(
            robust_nash_winner(preference_tensor), preference_tensor
        )["nash"],
    }


def optimal_losses(optima: dict[str, float]) -> dict[str, float]:
    """The optimal Blackwell loss of each target. The Nash target sits at its own optimum."""
    return {
        "orthant": 0.5 - optima["egalitarian"],
        "half_space": 0.5 - optima["utilitarian"],
        "nash": 0.0,
    }


def blackwell_loss(
    policy: np.ndarray, preference_tensor: np.ndarray, target: str, nash_level: float
) -> float:
    """Worst-case l-infinity distance of the policy's profiles to the target set.

    The orthant and half-space sit at level 1/2, the Nash target at ``nash_level``.
    """
    profiles = comparator_profiles(policy, preference_tensor)
    if target == "nash":
        return float(nash_shortfall(profiles.T, nash_level).max())
    return max(
        0.0, float(0.5 - welfare_values(profiles)[TARGET_WELFARES[target]].min())
    )


def selection_policies(
    proxy_tensor: np.ndarray,
    bradley_terry: bool,
    nash_level: float,
    error_budget: float = 0.0,
    method_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Each method's mixture over the pool, selecting on the proxy's tensor.

    ``nash_level`` is the level of the Nash target and ``error_budget`` the
    budget of the robust Nash algorithm. Best-of-N runs only for a
    Bradley-Terry proxy, on the rewards its tensor encodes.
    ``method_names`` restricts the methods that run.
    """
    methods = {
        "uniform": lambda: uniform_policy(proxy_tensor.shape[1]),
        "max_mean_win_rate": lambda: max_mean_win_rate(proxy_tensor),
        "maximin": lambda: maximin(proxy_tensor),
        "blackwell": lambda: blackwell_winner(proxy_tensor),
        "scalarised_nash": lambda: scalarised_nash(proxy_tensor),
        "blackwell_nash": lambda: nash_target_winner(proxy_tensor, nash_level),
        "robust_nash": lambda: robust_nash_winner(proxy_tensor),
        "budgeted_nash": lambda: budgeted_nash_winner(proxy_tensor, error_budget),
    }
    if bradley_terry:
        methods["best_of_n"] = lambda: best_of_n(preferences_to_rewards(proxy_tensor))
    return {
        method_name: select()
        for method_name, select in methods.items()
        if method_names is None or method_name in method_names
    }


def welfare_columns(
    policy: np.ndarray, gold_tensor: np.ndarray, optima: dict[str, float]
) -> dict[str, float]:
    """The policy's robust welfare, the optimum and the regret for each index."""
    achieved = robust_welfare(policy, gold_tensor)
    return (
        {f"{name}_welfare": achieved[name] for name in WELFARES}
        | {f"{name}_optimum": optima[name] for name in WELFARES}
        | {
            f"{name}_regret": REGRET_SCALES[name] * (optima[name] - achieved[name])
            for name in WELFARES
        }
    )


def subgroup_label(subgroup: tuple[int, ...]) -> str:
    """One-based participant positions, such as "1,3"."""
    return ",".join(str(position + 1) for position in subgroup)


def method_results(
    groups: pd.DataFrame,
    proxy_tensors: dict[str, np.ndarray],
    gold_tensors: dict[str, np.ndarray],
    proxy_name: str,
    subgroups: list[tuple[int, ...]],
    bradley_terry: bool = False,
    method_names: list[str] | None = None,
) -> pd.DataFrame:
    """Welfare regret of every method per instance, selecting on the proxy and grading on the gold.

    The proxy may be the gold itself, as a reference; ``proxy_name`` fills
    the ``selector`` column.

    An instance is a question and a subgroup of its participants, and selection
    and grading see only the subgroup. The Nash target's level is the gold
    optimum and the error budget is the proxy's model error against the
    gold. Methods with a target also record their Blackwell regret.
    """
    result_rows = []
    for question_id in groups["question_id"]:
        for subgroup in subgroups:
            proxy_tensor = proxy_tensors[question_id][list(subgroup)]
            gold_tensor = gold_tensors[question_id][list(subgroup)]
            optima = welfare_optima(gold_tensor)
            losses = optimal_losses(optima)
            policies = selection_policies(
                proxy_tensor,
                bradley_terry,
                optima["nash"],
                float(model_error(proxy_tensor, gold_tensor).max()),
                method_names,
            )
            for method_name, policy in policies.items():
                target = METHOD_TARGETS.get(method_name)
                result_rows.append(
                    {
                        "selector": proxy_name,
                        "subgroup": subgroup_label(subgroup),
                        "group_size": len(subgroup),
                        "question_id": question_id,
                        "method": method_name,
                    }
                    | welfare_columns(policy, gold_tensor, optima)
                    | {
                        "blackwell_regret": (
                            blackwell_loss(policy, gold_tensor, target, optima["nash"])
                            - losses[target]
                        )
                        if target
                        else np.nan
                    }
                )
    return pd.DataFrame(result_rows)


def model_error(proxy_tensor: np.ndarray, gold_tensor: np.ndarray) -> np.ndarray:
    """Each group's root mean square error over uniformly drawn ordered pairs."""
    return np.sqrt(((proxy_tensor - gold_tensor) ** 2).mean(axis=(1, 2)))


def kind_subsets(
    candidate_kinds: np.ndarray,
    kind_counts: dict[str, int],
    subset_count: int,
    random_generator: np.random.Generator,
) -> list[np.ndarray]:
    """Sorted candidate positions holding ``kind_counts[kind]`` candidates of each kind.

    Each subset draws without replacement within a kind. A composition that
    takes every candidate of each kind it names has a single subset.
    """
    positions = {kind: np.flatnonzero(candidate_kinds == kind) for kind in kind_counts}
    if all(len(positions[kind]) == count for kind, count in kind_counts.items()):
        return [np.sort(np.concatenate(list(positions.values())))]
    return [
        np.sort(
            np.concatenate(
                [
                    random_generator.choice(positions[kind], size=count, replace=False)
                    for kind, count in kind_counts.items()
                ]
            )
        )
        for _ in range(subset_count)
    ]


def pool_size_results(
    groups: pd.DataFrame,
    proxy_tensors: dict[str, np.ndarray],
    gold_tensors: dict[str, np.ndarray],
    candidate_kinds: dict[str, np.ndarray],
    pool_sizes: list[int],
    subset_count: int,
    bradley_terry: bool = True,
    seed: int = 1810,
) -> pd.DataFrame:
    """Robust welfare of each method's deployed policy per group and pool size.

    The whole pool is the response space and every candidate a comparator. A
    pool of size k holds equally many candidates of each kind, drawn without
    replacement, and the deployed policy averages the method's mixture over
    ``subset_count`` pools. The Nash target's level is the gold optimum of the
    whole pool.
    """
    random_generator = np.random.default_rng(seed)
    result_rows = []
    for question_id in groups["question_id"]:
        proxy_tensor = proxy_tensors[question_id]
        gold_tensor = gold_tensors[question_id]
        kinds = candidate_kinds[question_id]
        kind_names = sorted(set(kinds))
        optima = welfare_optima(gold_tensor)
        for pool_size in pool_sizes:
            subsets = kind_subsets(
                kinds,
                {kind: pool_size // len(kind_names) for kind in kind_names},
                subset_count,
                random_generator,
            )
            deployed: dict[str, np.ndarray] = {}
            for subset in subsets:
                policies = selection_policies(
                    proxy_tensor[:, subset][:, :, subset],
                    bradley_terry,
                    optima["nash"],
                    method_names=MAIN_METHODS,
                )
                for method_name, policy in policies.items():
                    deployed.setdefault(method_name, np.zeros(len(kinds)))
                    deployed[method_name][subset] += policy / len(subsets)
            result_rows.extend(
                {"question_id": question_id, "pool_size": pool_size, "method": name}
                | welfare_columns(policy, gold_tensor, optima)
                for name, policy in deployed.items()
            )
    return pd.DataFrame(result_rows)


def targeting_results(
    groups: pd.DataFrame,
    proxy_tensors: dict[str, np.ndarray],
    gold_tensors: dict[str, np.ndarray],
    candidate_kinds: dict[str, np.ndarray],
    levels: dict[str, dict[str, int]],
    subset_count: int,
    bradley_terry: bool = True,
    seed: int = 1810,
) -> pd.DataFrame:
    """Robust welfare of each method per group and targeting level, averaged over subsets.

    A level gives the candidate count of each kind. Each of its subsets is a
    response space of its own, its candidates the only comparators, and the
    Nash target's level is the subset's gold optimum. The orthant's optimal
    loss is one half minus the egalitarian optimum.
    """
    random_generator = np.random.default_rng(seed)
    result_rows = []
    for question_id in groups["question_id"]:
        for level_name, kind_counts in levels.items():
            subset_rows = []
            for subset in kind_subsets(
                candidate_kinds[question_id],
                kind_counts,
                subset_count,
                random_generator,
            ):
                gold_tensor = gold_tensors[question_id][:, subset][:, :, subset]
                optima = welfare_optima(gold_tensor)
                policies = selection_policies(
                    proxy_tensors[question_id][:, subset][:, :, subset],
                    bradley_terry,
                    optima["nash"],
                    method_names=MAIN_METHODS,
                )
                subset_rows.extend(
                    {"method": method_name}
                    | welfare_columns(policy, gold_tensor, optima)
                    | {"orthant_optimal_loss": 0.5 - optima["egalitarian"]}
                    for method_name, policy in policies.items()
                )
            averaged = (
                pd.DataFrame(subset_rows).groupby("method", sort=False).mean()
            ).reset_index()  # pyright: ignore[reportAttributeAccessIssue]
            result_rows.extend(
                averaged.assign(question_id=question_id, level=level_name).to_dict(
                    "records"
                )
            )
    return pd.DataFrame(result_rows)


def accuracy(proxy_tensor: np.ndarray, gold_tensor: np.ndarray) -> float:
    """Share of the gold's ordered pairs with a preference that the proxy orders the same way."""
    preferred = gold_tensor != 0.5
    return float(((proxy_tensor > 0.5) == (gold_tensor > 0.5))[preferred].mean())


def paired_gaps(results: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Best-of-Blackwell's robust welfare minus each baseline's, per welfare and group, summarised.

    Each welfare's Best-of-Blackwell method is the one whose target is that
    welfare's upper contour set. Baselines missing from ``results`` are skipped.
    """
    index_columns = [*group_columns, "question_id"]
    gap_frames = []
    for welfare, blackwell_method in WELFARE_METHODS.items():
        welfare_column = f"{welfare}_welfare"
        method_welfare = {
            method_name: method_rows.set_index(index_columns)[welfare_column]
            for method_name, method_rows in results.groupby("method")
        }
        gap_frames.extend(
            (method_welfare[blackwell_method] - method_welfare[baseline])
            .rename("value")
            .reset_index()
            .assign(welfare=welfare, baseline=baseline)
            for baseline in BASELINES
            if baseline in method_welfare
        )
    return bootstrap_summary(
        pd.concat(gap_frames, ignore_index=True),
        [*group_columns, "welfare", "baseline"],
        "value",
    )


def bootstrap_summary(
    frame: pd.DataFrame, group_columns: list[str], value_column: str
) -> pd.DataFrame:
    """Mean of ``value_column`` per group with a 95% bootstrap interval over questions.

    Rows of one question are averaged before resampling, so instances that
    share a question count once.
    """
    summary_rows = []
    for group_values, group_frame in frame.groupby(group_columns, sort=False):
        values: np.ndarray = (
            group_frame.groupby("question_id")[value_column].mean().to_numpy()  # pyright: ignore[reportAttributeAccessIssue, reportAssignmentType]
        )
        low, high = paired_bootstrap_interval(values)
        summary_rows.append(
            dict(zip(group_columns, group_values, strict=True))  # pyright: ignore[reportCallIssue, reportArgumentType]
            | {
                "value": values.mean(),
                "interval_low": low,
                "interval_high": high,
                "instances": len(values),
            }
        )
    return pd.DataFrame(summary_rows)


def paired_bootstrap_interval(
    differences: np.ndarray, sample_count: int = 10000, seed: int = 1810
) -> tuple[float, float]:
    """95% interval of the mean paired difference, resampling instances."""
    random_generator = np.random.default_rng(seed)
    resampling_weights = random_generator.multinomial(
        len(differences),
        np.full(len(differences), 1.0 / len(differences)),
        size=sample_count,
    )
    resampled_means = resampling_weights @ differences / len(differences)
    low, high = np.quantile(resampled_means, [0.025, 0.975])
    return float(low), float(high)
