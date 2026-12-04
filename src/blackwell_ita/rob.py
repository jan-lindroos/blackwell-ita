"""RoB (Blackwell Robust Nash) on a pool of distinct candidate responses."""

import json
import warnings
from collections.abc import Iterator, Mapping, Sequence
from itertools import product
from typing import NamedTuple

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog
from scipy.special import rel_entr


class RoBResult(NamedTuple):
    policy: np.ndarray
    welfare: float  # lower bound on the policy's worst-opponent geometric mean
    objective: float  # welfare minus beta * KL(policy || counts / N)
    gap: float  # numerical global upper bound minus the attained objective


def geometric_mean(values):
    with np.errstate(divide="ignore"):
        return np.exp(np.log(values).mean(axis=0))


def preference_tensor(values):
    """Validate one local table and remove reciprocity roundoff."""
    p = np.asarray(values, dtype=float)
    if p.ndim == 2:
        p = p[None, :, :]
    if (
        p.ndim != 3
        or 0 in p.shape
        or p.shape[1] != p.shape[2]
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.allclose(p + p.swapaxes(1, 2), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError(
            "Expected reciprocal (group, candidate, opponent) probabilities"
        )
    return (p + (1 - p.swapaxes(1, 2))) / 2


class RoB:
    """Build once per pool, then solve for different error budgets and KL costs.

    preferences[g, i, j] is the probability that group g prefers i to j.
    counts gives the number of draws of each distinct candidate (default one).
    The objective is the worst opponent's geometric mean of robust group win
    rates, minus beta times the policy's KL divergence from the draw frequencies.
    """

    def __init__(self, preferences, counts=None):
        self.center = preference_tensor(preferences)
        groups, size, _ = self.center.shape
        counts = np.ones(size, dtype=int) if counts is None else np.asarray(counts)
        if (
            counts.shape != (size,)
            or counts.dtype.kind not in "iu"
            or np.any(counts <= 0)
        ):
            raise ValueError("counts must contain one positive integer per candidate")
        self.mu = counts / counts.sum(dtype=float)
        self.caps = self.center.copy()
        self.caps[:, np.arange(size), np.arange(size)] = 0
        self.scale = np.sqrt(2 * self.mu[:, None] * self.mu[None, :])
        if size == 1:
            return

        self.radius = cp.Parameter(groups, nonneg=True)
        self.beta = cp.Parameter(nonneg=True)
        self.level = cp.Parameter()
        self.pi = cp.Variable(size, nonneg=True)
        distance = cp.Variable(nonneg=True)
        target = cp.Variable((groups, size), nonneg=True)
        kl = cp.Variable(nonneg=True)
        constraints = [
            cp.sum(self.pi) == 1,
            target <= 1,
            cp.sum(cp.rel_entr(self.pi, self.mu)) <= kl,
        ]
        # Reciprocal row/column moves give weights 2*mu_i*mu_j in the column dual.
        for g in range(groups):
            dual = cp.Variable((size, size), nonneg=True)
            payoff = self.pi / 2 + cp.sum(cp.multiply(self.caps[g], dual), axis=0)
            penalty = self.radius[g] * cp.norm(
                cp.multiply(1 / self.scale, dual), 2, axis=0
            )
            constraints += [
                dual <= cp.reshape(self.pi, (size, 1), order="F"),
                cp.diag(dual) == 0,
                target[g] <= payoff - penalty + distance,
            ]
        for j in range(size):
            welfare = target[0, j] if groups == 1 else cp.geo_mean(target[:, j])
            constraints.append(welfare >= self.level + self.beta * kl)
        self.problem = cp.Problem(cp.Minimize(distance), constraints)

    def _bounds(self, pi, radius, beta):
        """Bound attained welfare and construct global affine upper bounds."""
        # Solve each capped L2 column problem by bisection on its norm multiplier.
        caps = self.caps * self.scale * (pi[:, None] > 0)
        direction = pi[:, None] / self.scale
        norm = np.linalg.norm(direction, axis=0)
        budget = radius[:, None]
        positive_budget = np.where(budget > 0, budget, 1)
        unit_step = (direction / norm) * budget[:, None, :]
        low = np.zeros_like(caps[:, 0])
        high = np.ones_like(low)
        saturated = np.linalg.norm(caps, axis=1) <= budget
        if np.any((budget > 0) & ~saturated):
            for _ in range(54):
                mid = (low + high) / 2
                excess = (
                    np.linalg.norm(
                        np.minimum(caps, unit_step / mid[:, None, :]), axis=1
                    )
                    > budget
                )
                low, high = np.where(excess, mid, low), np.where(excess, high, mid)
        move = np.where(
            saturated[:, None, :], caps, np.minimum(caps, unit_step / high[:, None, :])
        )
        move *= np.minimum(
            1, budget / np.maximum(np.linalg.norm(move, axis=1), 1e-300)
        )[:, None, :]
        adverse = self.center - np.minimum(self.caps, move / self.scale)
        multiplier = np.where(saturated, 0, high * norm / positive_budget)
        dual = np.minimum(
            pi[:, None], multiplier[:, None, :] * self.scale**2 * self.caps
        )
        floors = (
            pi / 2
            + np.sum(self.caps * dual, axis=1)
            - budget * np.linalg.norm(dual / self.scale, axis=1)
        )
        wins = np.einsum("i,gij->gj", pi, adverse)
        floors = np.where(budget == 0, wins, np.maximum(pi / 2, floors - 1e-10))
        welfare = max(0.0, float(geometric_mean(floors).min()) - 1e-10)

        # AM-GM on feasible adversarial columns and the tangent bound on -KL.
        reference_wins = np.maximum(wins, 1e-12)
        weights = geometric_mean(reference_wins) / (len(wins) * reference_wins)
        cuts = np.einsum("gj,gij->ji", weights, adverse)
        reference = np.maximum(pi, 1e-12)
        cuts -= beta * np.log((reference / reference.sum()) / self.mu)
        return welfare, cuts + 1e-10 * (1 + np.abs(cuts))

    def solve(self, epsilon, beta=0.0, *, tolerance=1e-6):
        """Search Blackwell target levels with radius 1.5 * epsilon per group."""
        epsilon = np.asarray(epsilon, dtype=float)
        if (
            epsilon.shape not in ((), (len(self.center),))
            or not np.isfinite(epsilon).all()
            or np.any(epsilon < 0)
        ):
            raise ValueError("epsilon must be nonnegative and scalar or per group")
        if (
            not np.isfinite(beta)
            or beta < 0
            or not np.isfinite(tolerance)
            or tolerance <= 0
        ):
            raise ValueError(
                "beta must be finite and nonnegative and tolerance must be positive"
            )
        size = len(self.mu)
        if size == 1:
            return RoBResult(np.ones(1), 0.5, 0.5, 0.0)
        # All legal probability differences are at most one in weighted RMS.
        radius = np.broadcast_to(1.5 * np.minimum(epsilon, 1), (len(self.center),))
        self.radius.value, self.beta.value = radius, beta
        best = candidate = self.mu.copy()
        best_welfare, first_cuts = self._bounds(best, radius, beta)
        lower, upper = best_welfare, 0.5
        cuts = [first_cuts]
        for iteration in range(64):
            if upper - lower <= tolerance:
                break
            self.level.value = upper + (0 if iteration == 0 else tolerance / 4)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="geo_mean is being approximated"
                )
                # The bounds below certify each proposal, including inaccurate solves.
                warnings.filterwarnings(
                    "ignore", message=r"Solution may be inaccurate\."
                )
                try:
                    self.problem.solve(
                        solver=cp.CLARABEL,
                        tol_gap_abs=1e-10,
                        tol_gap_rel=1e-10,
                        tol_feas=1e-10,
                        max_iter=500,
                    )
                except cp.SolverError:
                    self.problem.solve(solver=cp.SCS, eps=1e-7, max_iters=30_000)
            if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                raise RuntimeError(f"RoB target solve failed: {self.problem.status}")
            for proposal in (self.pi.value, candidate):
                if (
                    proposal is None
                    or not np.isfinite(proposal).all()
                    or np.max(proposal) <= 0
                ):
                    raise RuntimeError("RoB solver returned an invalid policy")
                pi = np.maximum(proposal, 0)
                pi = pi / pi.sum()
                welfare, support = self._bounds(pi, radius, beta)
                value = welfare - beta * max(0.0, float(rel_entr(pi, self.mu).sum()))
                if value > lower:
                    best, best_welfare, lower = pi, welfare, value
                cuts.append(support)
            # Any convex combination of the cuts bounds the optimum on the simplex.
            planes = np.vstack(cuts)
            master = linprog(
                np.r_[np.zeros(size), -1],
                A_ub=np.c_[-planes, np.ones(len(planes))],
                b_ub=np.zeros(len(planes)),
                A_eq=[np.r_[np.ones(size), 0]],
                b_eq=[1],
                bounds=[(0, None)] * size + [(None, None)],
                method="highs",
            )
            if not master.success:
                raise RuntimeError(f"RoB bound solve failed: {master.message}")
            candidate = master.x[:size]
            weights = np.maximum(-master.ineqlin.marginals, 0)
            if weights.sum() > 0:
                upper = min(
                    upper, float((weights / weights.sum() @ planes).max()) + 1e-10
                )
            if upper < lower - 1e-9:
                raise RuntimeError("Inconsistent RoB objective bounds")
        if upper - lower > tolerance:
            raise RuntimeError(
                f"RoB did not reach tolerance {tolerance:g} (gap {upper - lower:g})"
            )
        return RoBResult(best, best_welfare, lower, max(0.0, upper - lower))


# Absolute RMS budgets in probability units, or multipliers of a base budget
ALPHAS = (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1)
# Normalised KL costs, beta = b / log(N)
B_GRID = (0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.035, 0.05, 0.1)
SWEEP_COLUMNS = (
    "question",
    "n",
    "repeat",
    "alpha",
    "epsilon_effective",
    "b",
    "beta",
    "indices",
    "policy",
    "robust_welfare",
    "objective",
    "gap",
    "proxy_welfare",
    "gold_welfare",
)


def sweep_rows(
    proxy: Mapping[str, np.ndarray],
    gold: Mapping[str, np.ndarray],
    questions: Sequence[str],
    base_budget: Mapping[str, np.ndarray] | Sequence[float],
    alphas: Sequence[float],
    coefficients: Sequence[float],
    normalise_kl: bool,
    sizes: Sequence[int],
    repeats: int,
    seed: int,
) -> Iterator[tuple]:
    """Select a RoB policy on the proxy and score it on both proxy and gold.

    Yields one ``SWEEP_COLUMNS`` row per question, pool, alpha and KL
    coefficient. ``base_budget`` maps a question to its base RMS budget or is
    one shared budget. Pools draw with replacement, seeded by the question's
    position among every proxy key, so limiting ``questions`` leaves the other
    draws unchanged. With ``normalise_kl`` a coefficient is b, beta = b / log(N)
    for N > 1 and zero for N = 1; otherwise it is beta itself.
    """
    for number, key in enumerate(sorted(proxy)):
        if key not in questions:
            continue
        tensor = preference_tensor(proxy[key])
        reference = preference_tensor(gold[key])
        if reference.shape != tensor.shape:
            raise ValueError(f"Proxy and gold tensor shapes differ for {key!r}")
        base = np.asarray(
            base_budget[key] if isinstance(base_budget, Mapping) else base_budget,
            dtype=float,
        )
        if base.shape == (1,):
            base = base[0]
        if (
            base.shape not in ((), (len(tensor),))
            or not np.isfinite(base).all()
            or np.any(base < 0)
        ):
            raise ValueError(f"Invalid base RMS budget for {key!r}")
        rng = np.random.default_rng([seed, number])
        for repeat in range(repeats):
            draw = rng.integers(tensor.shape[1], size=max(sizes))
            for n in sizes:
                ids, counts = np.unique(draw[:n], return_counts=True)
                proxy_panel = tensor[:, ids, :]
                gold_panel = reference[:, ids, :]
                rob = RoB(proxy_panel[:, :, ids], counts)
                for alpha, coefficient in product(alphas, coefficients):
                    b, beta = "", coefficient
                    if normalise_kl:
                        b, beta = coefficient, coefficient / np.log(n) if n > 1 else 0.0
                    epsilon = alpha * base
                    result = rob.solve(epsilon, beta)
                    yield (
                        key,
                        n,
                        repeat,
                        alpha,
                        json.dumps(epsilon.tolist()),
                        b,
                        beta,
                        json.dumps(ids.tolist()),
                        json.dumps(result.policy.tolist()),
                        result.welfare,
                        result.objective,
                        result.gap,
                        geometric_mean(result.policy @ proxy_panel).min(),
                        geometric_mean(result.policy @ gold_panel).min(),
                    )
