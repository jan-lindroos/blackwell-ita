"""Select a RoB policy on the proxy and score it on both proxy and gold.

    uv run python run_rob.py proxy.npz --gold gold.npz > results.csv

The two local NPZs are keyed by question ID. Each (group, candidate, opponent)
tensor must use the same group and candidate order in both files.
Each CSV row scores one policy against all opponents in both panels.
By default, --alpha sweeps absolute RMS error budgets in probability units.
Supply --epsilon or --epsilon-file to scale the grid by a calibrated base budget.
"""

import argparse
import csv
import json
import sys
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np

from blackwell_ita.rob import RoB, geometric_mean, preference_tensor

ALPHAS = (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1)
B_GRID = (0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.035, 0.05, 0.1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("proxy", type=Path, metavar="PROXY.npz", help="Local proxy NPZ")
    parser.add_argument(
        "--gold", required=True, type=Path, metavar="GOLD.npz", help="Local gold NPZ"
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--epsilon",
        nargs="+",
        type=float,
        default=(1.0,),
        help="Base RMS probability error, shared or per group",
    )
    budget.add_argument(
        "--epsilon-file",
        type=Path,
        help="Local NPZ of scalar or per-group budgets keyed by question",
    )
    parser.add_argument(
        "--alpha",
        nargs="+",
        type=float,
        default=ALPHAS,
        help="Absolute RMS budgets or multipliers of a supplied base budget",
    )
    cost = parser.add_mutually_exclusive_group()
    cost.add_argument(
        "--b",
        nargs="+",
        type=float,
        help="Normalised KL grid, beta=b/log(N) for N>1 and zero for N=1",
    )
    cost.add_argument(
        "--beta", nargs="+", type=float, help="Sweep the KL coefficients directly"
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=(4, 8, 16, 32),
        help="Draws per pool, with replacement",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Paired pools per question and size (default 1)",
    )
    parser.add_argument("--seed", type=int, default=1810)
    parser.add_argument("--question", help="Limit the sweep to one NPZ key")
    args = parser.parse_args()
    coefficients = args.beta if args.beta is not None else (args.b or B_GRID)
    grid = np.asarray([*args.alpha, *coefficients], dtype=float)
    if not np.isfinite(grid).all() or np.any(grid < 0):
        parser.error("Alpha and KL grid values must be finite and nonnegative")
    if args.seed < 0 or args.repeats < 1 or min(args.sizes) < 1:
        parser.error(
            "Pool sizes and repeats must be positive and the seed must be nonnegative"
        )
    if not args.proxy.is_file():
        parser.error(f"Proxy NPZ not found at {args.proxy}")
    if not args.gold.is_file():
        parser.error(f"Gold NPZ not found at {args.gold}")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    with ExitStack() as files:
        proxy = files.enter_context(np.load(args.proxy, allow_pickle=False))
        gold = files.enter_context(np.load(args.gold, allow_pickle=False))
        budgets = (
            files.enter_context(np.load(args.epsilon_file, allow_pickle=False))
            if args.epsilon_file
            else None
        )
        if not proxy.files or (
            args.question is not None and args.question not in proxy.files
        ):
            parser.error("No matching question in the proxy NPZ")
        selected = [args.question] if args.question is not None else proxy.files
        missing = sorted(set(selected).difference(gold.files))
        if missing:
            parser.error(f"Gold NPZ lacks a matching tensor for {missing[0]!r}")
        writer.writerow(
            (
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
        )
        for number, key in enumerate(sorted(proxy.files)):
            if args.question is not None and key != args.question:
                continue
            tensor = preference_tensor(proxy[key])
            reference = preference_tensor(gold[key])
            if reference.shape != tensor.shape:
                parser.error(f"Proxy and gold tensor shapes differ for {key!r}")
            base = np.asarray(
                budgets[key] if budgets is not None else args.epsilon, dtype=float
            )
            if base.shape == (1,):
                base = base[0]
            if (
                base.shape not in ((), (len(tensor),))
                or not np.isfinite(base).all()
                or np.any(base < 0)
            ):
                raise ValueError(f"Invalid base RMS budget for {key!r}")
            rng = np.random.default_rng([args.seed, number])
            for repeat in range(args.repeats):
                draw = rng.integers(tensor.shape[1], size=max(args.sizes))
                for n in args.sizes:
                    ids, counts = np.unique(draw[:n], return_counts=True)
                    proxy_panel = tensor[:, ids, :]
                    gold_panel = reference[:, ids, :]
                    rob = RoB(proxy_panel[:, :, ids], counts)
                    for alpha, coefficient in product(args.alpha, coefficients):
                        b, beta = "", coefficient
                        if args.beta is None:
                            b, beta = (
                                coefficient,
                                coefficient / np.log(n) if n > 1 else 0.0,
                            )
                        epsilon = alpha * base
                        result = rob.solve(epsilon, beta)
                        writer.writerow(
                            (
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
                        )


if __name__ == "__main__":
    main()
