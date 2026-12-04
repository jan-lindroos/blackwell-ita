import csv
import io

import numpy as np
import pandas as pd
import pytest

from blackwell_ita import cli, pipeline
from blackwell_ita.runs import RUNS, smoke_jobs, stage_jobs


def parse(*arguments: str):
    return cli.build_parser().parse_args(arguments)


def test_scoring_defaults_to_every_split_the_stage_scores():
    assert parse("score-gold", "--run", "gemma").split == pipeline.SPLITS
    assert parse(
        "score-proxy", "--run", "qwen", "--proxy", "llama3_1b_pairwise"
    ).split == ["test", "paper"]
    assert parse("results", "--run", "gemma").split == "test"


@pytest.mark.parametrize(
    "arguments",
    [
        ["train-gold"],
        ["train-gold", "--run", "unknown"],
        ["score-proxy", "--run", "gemma", "--split", "train", "--proxy", "x"],
        ["results", "--run", "gemma", "--split", "train"],
        ["rob", "proxy.npz", "--gold", "gold.npz", "--b", "0", "--beta", "0"],
    ],
)
def test_invalid_arguments_exit_with_a_usage_error(arguments):
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(arguments)
    assert exit_info.value.code == 2


def test_a_proxy_from_another_run_is_a_usage_error(monkeypatch):
    monkeypatch.setattr(pipeline, "train_proxy", pytest.fail)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["train-proxy", "--run", "gemma", "--proxy", "llama3_1b_pairwise"])
    assert exit_info.value.code == 2


def test_stages_get_the_run_and_splits(monkeypatch, capsys):
    calls = []

    def score_gold(run, splits):
        calls.append((run.name, splits))
        return pd.Series({"gold_paper.npz": 3})

    monkeypatch.setattr(pipeline, "score_gold", score_gold)
    cli.main(["score-gold", "--run", "qwen", "--split", "paper"])
    assert calls == [("qwen", ["paper"])]
    assert "gold_paper.npz" in capsys.readouterr().out


def test_a_missing_input_exits_with_its_message(monkeypatch, capsys):
    def train_gold(run):
        raise pipeline.MissingInputError("run `blackwell-ita data` first")

    monkeypatch.setattr(pipeline, "train_gold", train_gold)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["train-gold", "--run", "gemma"])
    assert exit_info.value.code == 1
    assert "blackwell-ita data" in capsys.readouterr().err


def test_rob_writes_one_csv_row_per_pool_and_grid_point(tmp_path, monkeypatch):
    preferences = np.array([[[0.5, 0.7, 0.4], [0.3, 0.5, 0.6], [0.6, 0.4, 0.5]]])
    np.savez(tmp_path / "proxy.npz", q1=preferences, q2=preferences)
    np.savez(tmp_path / "gold.npz", q1=preferences, q2=preferences)
    output = io.StringIO()
    monkeypatch.setattr("sys.stdout", output)
    cli.main(
        [
            "rob",
            str(tmp_path / "proxy.npz"),
            "--gold",
            str(tmp_path / "gold.npz"),
            "--alpha",
            "0",
            "0.1",
            "--b",
            "0",
            "--sizes",
            "2",
            "3",
            "--question",
            "q2",
        ]
    )
    rows = list(csv.reader(io.StringIO(output.getvalue())))
    assert tuple(rows[0]) == cli.rob.SWEEP_COLUMNS
    assert len(rows) == 1 + 2 * 2
    assert {row[0] for row in rows[1:]} == {"q2"}


def test_rob_rejects_a_missing_npz(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["rob", str(tmp_path / "proxy.npz"), "--gold", "gold.npz"])
    assert exit_info.value.code == 2


def test_jobs_lists_one_line_per_stage(capsys):
    cli.main(["jobs", "--run", "gemma"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "train-gold - gpu 3 1 48:00:00 train-gold --run gemma"
    assert lines[-1].startswith(
        "results score-gold-paper,score-qwen3_4b_bradley_terry,"
    )


def test_every_slurm_job_parses_as_the_sbatch_script_runs_it():
    # submit.sh reads each line's arguments after the six job fields, and
    # smoke.sbatch adds where to write the table
    for job in [job for run in RUNS.values() for job in stage_jobs(run)] + smoke_jobs():
        arguments = job.line().split()[6:]
        if job.kind == "smoke":
            arguments += ["--output", "smoke.tsv"]
        assert cli.build_parser().parse_args(arguments).command == job.arguments[0]


def test_only_rank_zero_prints(monkeypatch, capsys):
    monkeypatch.setenv("RANK", "1")
    cli.main(["jobs", "--smoke"])
    assert capsys.readouterr().out == ""
