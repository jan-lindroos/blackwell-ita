import warnings

import cvxpy as cp
import numpy as np


def check_preference_tensor(preference_tensor: np.ndarray) -> None:
    """Raise unless the tensor is (group, candidate, candidate) probabilities."""
    if (
        preference_tensor.ndim != 3
        or preference_tensor.shape[1] != preference_tensor.shape[2]
        or 0 in preference_tensor.shape
        or not np.isfinite(preference_tensor).all()
        or np.any((preference_tensor < 0) | (preference_tensor > 1))
    ):
        raise ValueError("Expected a (group, candidate, candidate) probability tensor")


def geometric_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """The geometric mean along ``axis``, zero where any value is zero."""
    with np.errstate(divide="ignore"):
        return np.exp(np.log(values).mean(axis=axis))


def solved_policy(problem: cp.Problem, policy: cp.Variable, method: str) -> np.ndarray:
    """The policy of a solved problem, raising unless the solve succeeded."""
    if (
        problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        or policy.value is None
    ):
        raise RuntimeError(f"{method} solve failed: {problem.status}")
    return clean_policy(np.asarray(policy.value))


def solve_geometric_means(problem: cp.Problem) -> None:
    """Solve a problem with geometric-mean constraints.

    Equal weights make the second-order cone form exact, and Clarabel's
    power cones fail on hard 0/1 preferences.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="geo_mean is being approximated")
        problem.solve(solver=cp.CLARABEL)


def blackwell_winner(
    preference_tensor: np.ndarray, threshold: float = 0.5
) -> np.ndarray:
    """Policy minimising the worst shortfall below ``threshold`` over groups.

    The orthant target set {z : z_k >= threshold}: minimise the largest
    max(0, threshold - P_k(policy, e_i)) over pure opponents i and groups k,
    as a linear programme in epigraph form.
    """
    check_preference_tensor(preference_tensor)
    policy = cp.Variable(preference_tensor.shape[1], nonneg=True)
    shortfall = cp.Variable(nonneg=True)
    constraints = [cp.sum(policy) == 1] + [
        group_preferences.T @ policy + shortfall >= threshold
        for group_preferences in preference_tensor
    ]
    problem = cp.Problem(cp.Minimize(shortfall), constraints)  # pyright: ignore[reportArgumentType]
    problem.solve(solver=cp.SCIPY, scipy_options={"method": "highs"})
    result = solved_policy(problem, policy, "blackwell_winner")
    attained = max(
        0.0,
        float((threshold - np.einsum("i,kij->kj", result, preference_tensor)).max()),
    )
    if abs(attained - float(np.asarray(problem.value))) > 1e-5:
        raise RuntimeError("Policy cleanup changed the target-set optimum")
    return result


def nash_target_winner(
    preference_tensor: np.ndarray, threshold: float = 0.5
) -> np.ndarray:
    """Minimax L-infinity distance to {z : geometric mean of z >= threshold}.

    The target is convex and upward closed, so the distance from z is the
    smallest t >= 0 with geo_mean(z + t) >= threshold. Each pure opponent adds
    one geometric-mean cone constraint.
    """
    check_preference_tensor(preference_tensor)
    if not 0 <= threshold <= 1:
        raise ValueError("The Nash target threshold must be in [0, 1]")
    candidate_count = preference_tensor.shape[1]
    policy = cp.Variable(candidate_count, nonneg=True)
    shortfall = cp.Variable(nonneg=True)
    constraints = [cp.sum(policy) == 1] + [
        cp.geo_mean(preference_tensor[:, :, opponent] @ policy + shortfall) >= threshold
        for opponent in range(candidate_count)
    ]
    problem = cp.Problem(cp.Minimize(shortfall), constraints)  # pyright: ignore[reportArgumentType]
    solve_geometric_means(problem)
    result = solved_policy(problem, policy, "nash_target_winner")
    attained = nash_shortfall(
        np.einsum("i,kij->kj", result, preference_tensor), threshold
    ).max()
    if abs(attained - float(np.asarray(problem.value))) > 1e-5:
        raise RuntimeError("Policy cleanup changed the target-set optimum")
    return result


def robust_nash_winner(preference_tensor: np.ndarray) -> np.ndarray:
    """Policy maximising the worst comparator's geometric mean of group win rates.

    The level-free Nash target: at its own optimum level the target set is
    reached exactly, so no level has to be chosen in advance.
    """
    check_preference_tensor(preference_tensor)
    candidate_count = preference_tensor.shape[1]
    policy = cp.Variable(candidate_count, nonneg=True)
    level = cp.Variable()
    constraints = [cp.sum(policy) == 1] + [
        cp.geo_mean(preference_tensor[:, :, opponent] @ policy) >= level
        for opponent in range(candidate_count)
    ]
    problem = cp.Problem(cp.Maximize(level), constraints)  # pyright: ignore[reportArgumentType]
    solve_geometric_means(problem)
    return solved_policy(problem, policy, "robust_nash_winner")


def budgeted_nash_winner(
    preference_tensor: np.ndarray, error_budget: float
) -> np.ndarray:
    """Robust Nash alignment with an error budget, on a pool of distinct candidates.

    Maximises the worst Nash welfare over every skew-symmetric kernel whose root
    mean square deviation from the tensor, under uniform reference weights, is
    at most 3/2 of the budget in every group. Each group's win rate against a
    pure opponent is its dual column problem: the opponent's own half plus the
    largest penalised score of the remaining mass.
    """
    check_preference_tensor(preference_tensor)
    if not np.isfinite(error_budget) or error_budget < 0:
        raise ValueError("The error budget must be finite and nonnegative")
    group_count, candidate_count = preference_tensor.shape[:2]
    policy = cp.Variable(candidate_count, nonneg=True)
    level = cp.Variable()
    floors = cp.Variable((group_count, candidate_count), nonneg=True)
    mass_by_row = cp.reshape(policy, (candidate_count, 1), order="F") @ np.ones(
        (1, candidate_count)
    )
    # Every ordered pair has reference weight 1 / n^2 and its reverse moves with it
    penalty = 1.5 * error_budget * candidate_count / np.sqrt(2)
    constraints = [cp.sum(policy) == 1]
    for group in range(group_count):
        scores = cp.Variable((candidate_count, candidate_count), nonneg=True)
        constraints += [
            scores <= mass_by_row,
            cp.diag(scores) == 0,
            floors[group] + penalty * cp.norm(scores, 2, axis=0)
            <= policy / 2
            + cp.sum(cp.multiply(preference_tensor[group], scores), axis=0),
        ]
    constraints += [
        cp.geo_mean(floors[:, opponent]) >= level for opponent in range(candidate_count)
    ]
    problem = cp.Problem(cp.Maximize(level), constraints)  # pyright: ignore[reportArgumentType]
    solve_geometric_means(problem)
    return solved_policy(problem, policy, "budgeted_nash_winner")


def nash_shortfall(values: np.ndarray, threshold: float) -> np.ndarray:
    """Per column, the smallest t >= 0 with geometric mean of values + t >= threshold.

    Values are (group, column) in [0, 1]. Bisection on [0, threshold], since
    adding the threshold itself always reaches the target.
    """
    low = np.zeros(values.shape[1])
    high = np.full(values.shape[1], float(threshold))
    for _ in range(60):
        middle = (low + high) / 2
        reached = geometric_mean(values + middle) >= threshold
        high = np.where(reached, middle, high)
        low = np.where(reached, low, middle)
    return np.where(geometric_mean(values) >= threshold, 0.0, high)


def von_neumann_winner(preference_matrix: np.ndarray) -> np.ndarray:
    """Nash equilibrium of the symmetric game: the one-group Blackwell winner."""
    return blackwell_winner(preference_matrix[None])


def scalarised_nash(preference_tensor: np.ndarray) -> np.ndarray:
    """Von Neumann winner of the group-averaged preference matrix."""
    return von_neumann_winner(preference_tensor.mean(axis=0))


def clean_policy(policy: np.ndarray, threshold: float = 1e-6) -> np.ndarray:
    """Clip the LP's numerical dust and renormalise."""
    weights = np.clip(policy, 0.0, None)
    weights[weights < threshold] = 0.0
    return weights / weights.sum()


def uniform_policy(candidate_count: int) -> np.ndarray:
    """Uniform random choice over the candidates."""
    return np.full(candidate_count, 1.0 / candidate_count)


def max_mean_win_rate(preference_tensor: np.ndarray) -> np.ndarray:
    """The candidate with the highest group-averaged win rate against a uniform opponent."""
    scores = preference_tensor.mean(axis=(0, 2))
    return np.eye(len(scores))[scores.argmax()]


def best_of_n(rewards: np.ndarray) -> np.ndarray:
    """Pick the largest group-averaged reward; rewards are (group, candidate).

    These are raw pointwise rewards, not averages of pairwise win probabilities.
    Ties choose the first candidate, as in max_mean_win_rate.
    """
    if rewards.ndim != 2 or 0 in rewards.shape or not np.isfinite(rewards).all():
        raise ValueError("Expected finite scalar rewards, shape (group, candidate)")
    return np.eye(rewards.shape[1])[rewards.mean(axis=0).argmax()]


def maximin(preference_tensor: np.ndarray) -> np.ndarray:
    """The candidate whose worst-off group has the highest win rate against a uniform opponent."""
    scores = preference_tensor.mean(axis=2).min(axis=0)
    return np.eye(len(scores))[scores.argmax()]
