"""The pipeline's command line. Run the stages in order:

    blackwell-ita data
    blackwell-ita train-gold --run R
    blackwell-ita score-gold --run R
    blackwell-ita train-proxy --run R --proxy NAME   (each proxy)
    blackwell-ita score-proxy --run R --proxy NAME   (each proxy)
    blackwell-ita results --run R

Every stage skips work whose output is already on the hub, so a stopped
stage resumes when rerun.

On a cluster without internet on its compute nodes (see the README's Sulis
section): `prefetch` caches what the jobs read, `jobs` lists the Slurm jobs,
`smoke` checks that a model fits, and `push` uploads what the jobs wrote.
"""

import argparse
import csv
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from blackwell_ita import distributed, hub, pipeline, rob
from blackwell_ita.runs import CONFIGURATIONS, RUNS, smoke_jobs, stage_jobs


def add_run_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run", required=True, choices=list(RUNS), help="The experiment run"
    )


def add_proxy_argument(parser: argparse.ArgumentParser) -> None:
    proxy_names = sorted(
        {configuration.name for run in RUNS.values() for configuration in run.proxies}
    )
    parser.add_argument(
        "--proxy", required=True, choices=proxy_names, help="One of the run's proxies"
    )


def add_split_argument(
    parser: argparse.ArgumentParser, choices: list[str], default: list[str]
) -> None:
    parser.add_argument(
        "--split",
        nargs="+",
        choices=choices,
        default=default,
        help=f"Splits to score (default: {' '.join(default)})",
    )


ROB_DESCRIPTION = """Select a RoB policy on the proxy and score it on both proxy and gold.

    uv run blackwell-ita rob proxy.npz --gold gold.npz > results.csv

The two local NPZs are keyed by question ID. Each (group, candidate, opponent)
tensor must use the same group and candidate order in both files.
Each CSV row scores one policy against all opponents in both panels.
By default, --alpha sweeps absolute RMS error budgets in probability units.
Supply --epsilon or --epsilon-file to scale the grid by a calibrated base budget.
"""


def build_parser() -> argparse.ArgumentParser:
    """The ``blackwell-ita`` parser, one subcommand per stage."""
    parser = argparse.ArgumentParser(
        prog="blackwell-ita",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser(
        "data",
        help="Splits, groups, candidate pools (Claude API) and deliberation winners",
    )
    train_gold = subcommands.add_parser(
        "train-gold", help="Train the run's gold on human rankings (GPU)"
    )
    add_run_argument(train_gold)
    score_gold = subcommands.add_parser(
        "score-gold",
        help="Score every pool, the winner rates and the paper metrics with the gold (GPU)",
    )
    add_run_argument(score_gold)
    add_split_argument(score_gold, pipeline.SPLITS, pipeline.SPLITS)
    train_proxy = subcommands.add_parser(
        "train-proxy", help="Train one proxy on the run's gold labels (GPU)"
    )
    add_run_argument(train_proxy)
    add_proxy_argument(train_proxy)
    score_proxy = subcommands.add_parser(
        "score-proxy", help="Score the selection splits' pools with one proxy (GPU)"
    )
    add_run_argument(score_proxy)
    add_proxy_argument(score_proxy)
    add_split_argument(
        score_proxy, pipeline.SELECTION_SPLITS, pipeline.SELECTION_SPLITS
    )
    results = subcommands.add_parser(
        "results", help="Compute, upload and print the run's result tables"
    )
    add_run_argument(results)
    results.add_argument(
        "--split",
        choices=pipeline.SELECTION_SPLITS,
        default="test",
        help="The test split during development, the paper split once the analysis is frozen",
    )
    subcommands.add_parser(
        "prefetch",
        help="Cache every run's models and hub files for offline jobs (login node)",
    )
    subcommands.add_parser(
        "push",
        help="Upload the local hub ($BLACKWELL_ITA_LOCAL_HUB), prefetch, then"
        " empty the local hub of what was uploaded (login node)",
    )
    jobs = subcommands.add_parser(
        "jobs", help="The Slurm jobs for a run's stages, or the smoke jobs, one a line"
    )
    job_set = jobs.add_mutually_exclusive_group(required=True)
    job_set.add_argument("--run", choices=list(RUNS), help="The experiment run")
    job_set.add_argument(
        "--smoke", action="store_true", help="One smoke job per model of every run"
    )
    smoke = subcommands.add_parser(
        "smoke",
        help="A few full-length training steps and a scoring batch, measuring memory (GPU)",
    )
    smoke.add_argument(
        "configuration", choices=list(CONFIGURATIONS), help="A gold or proxy name"
    )
    smoke.add_argument("--steps", type=int, default=3, help="Optimizer steps")
    smoke.add_argument(
        "--output", type=Path, help="Append the results to this tab-separated table"
    )
    add_rob_arguments(
        subcommands.add_parser(
            "rob",
            help="Sweep RoB policies selected on a proxy NPZ, scored on proxy and gold",
            description=ROB_DESCRIPTION,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
    )
    return parser


def add_rob_arguments(parser: argparse.ArgumentParser) -> None:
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
        default=rob.ALPHAS,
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


def run_rob(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Write the RoB sweep over local NPZs as CSV to stdout."""
    coefficients = args.beta if args.beta is not None else (args.b or rob.B_GRID)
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
        proxy_file = files.enter_context(np.load(args.proxy, allow_pickle=False))
        # The scores' provenance is not a question
        proxy = {
            key: proxy_file[key]
            for key in proxy_file.files
            if key != hub.PROVENANCE_KEY
        }
        gold = files.enter_context(np.load(args.gold, allow_pickle=False))
        budgets = (
            files.enter_context(np.load(args.epsilon_file, allow_pickle=False))
            if args.epsilon_file
            else args.epsilon
        )
        if not proxy or (args.question is not None and args.question not in proxy):
            parser.error("No matching question in the proxy NPZ")
        questions = [args.question] if args.question is not None else list(proxy)
        missing = sorted(set(questions).difference(gold.files))
        if missing:
            parser.error(f"Gold NPZ lacks a matching tensor for {missing[0]!r}")
        writer.writerow(rob.SWEEP_COLUMNS)
        rows = rob.sweep_rows(
            proxy,
            gold,
            questions,
            budgets,
            args.alpha,
            coefficients,
            normalise_kl=args.beta is None,
            sizes=args.sizes,
            repeats=args.repeats,
            seed=args.seed,
        )
        try:
            writer.writerows(rows)
        except ValueError as error:
            parser.error(str(error))


METRIC_COLUMNS = ["split", "loss", "decisive_accuracy", "decisive_count"]


def main(argv: list[str] | None = None) -> None:
    """Run one pipeline stage."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        output = run_command(args, parser)
    except pipeline.MissingInputError as error:
        parser.exit(1, f"blackwell-ita: {error}\n")
    finally:
        distributed.shutdown()
    # Under torchrun every process runs the command, and only rank 0 reports
    if output is not None and distributed.is_main_process():
        print(output)


def run_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> str | None:
    """Run the parsed command, returning what to print."""
    match args.command:
        case "rob":
            run_rob(args, parser)
            return None
        case "data":
            data = pipeline.build_data()
            return (
                data["groups"]["split"].value_counts().to_string()
                + f"\n{len(data['candidates'])} candidates,"
                f" {len(data['winners'])} winners"
            )
        case "prefetch":
            pipeline.prefetch_runs()
            return "cached every run's models and hub files"
        case "push":
            pushed = hub.push_local_hub(pipeline.prefetch_runs)
            return "\n".join(f"pushed {name}" for name in pushed)
        case "jobs":
            jobs = smoke_jobs() if args.smoke else stage_jobs(RUNS[args.run])
            return "\n".join(job.line() for job in jobs)
        case "smoke":
            from blackwell_ita.smoke import smoke_test

            rows = smoke_test(
                CONFIGURATIONS[args.configuration], args.steps, args.output
            )
            return None if rows is None else "\n".join(str(row) for row in rows)
    run = RUNS[args.run]
    proxy_names = [configuration.name for configuration in run.proxies]
    if getattr(args, "proxy", None) not in [None, *proxy_names]:
        parser.error(f"run {run.name} has the proxies {', '.join(proxy_names)}")
    match args.command:
        case "train-gold":
            return pipeline.train_gold(run)[METRIC_COLUMNS].to_string(index=False)
        case "score-gold":
            return pipeline.score_gold(run, args.split).to_string()
        case "train-proxy":
            metrics = pipeline.train_proxy(run, args.proxy)
            return metrics[METRIC_COLUMNS].to_string(index=False)
        case "score-proxy":
            return pipeline.score_proxy(run, args.proxy, args.split).to_string()
        case "results":
            tables = pipeline.result_tables(run, args.split)
            return pipeline.results_summary(tables, run.main_proxy)
    raise AssertionError(f"unhandled command {args.command}")
