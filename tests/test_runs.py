from dataclasses import replace

import pytest

from blackwell_ita.habermas import DATA_PREFIX
from blackwell_ita.runs import GEMMA_RUN, QWEN_RUN, RUNS, stage_jobs


def test_runs_keep_their_files_under_prefixes_of_their_own():
    prefixes = [
        prefix
        for run in RUNS.values()
        for prefix in [run.artifacts_prefix, run.proxy_prefix]
    ]
    assert len(prefixes) == len(set(prefixes))
    # Score files share the dataset repository with the human data
    assert [
        run.name for run in RUNS.values() if run.artifacts_prefix == DATA_PREFIX
    ] == [GEMMA_RUN.name]
    # The gemma run's files predate named runs, and keep their names
    assert (GEMMA_RUN.artifacts_prefix, GEMMA_RUN.proxy_prefix) == (
        "habermas-gold",
        "habermas-selector",
    )
    assert GEMMA_RUN.gold.checkpoint_filename == "gemma4_31b_pairwise_lora.pt"


def test_every_run_selects_its_grids_with_one_of_its_proxies():
    assert all(run.main_proxy in run.proxies for run in RUNS.values())


def test_a_configuration_that_cannot_split_its_batch_fails_at_definition():
    with pytest.raises(ValueError):
        replace(QWEN_RUN.gold, micro_batch_size=5)
    with pytest.raises(ValueError):
        replace(QWEN_RUN.gold, strategy="single_gpu")


@pytest.mark.parametrize("run", list(RUNS.values()), ids=list(RUNS))
def test_stage_jobs_come_after_the_jobs_they_need(run):
    jobs = stage_jobs(run)
    seen = set()
    for job in jobs:
        assert set(job.after) <= seen
        seen.add(job.name)
    assert len(seen) == len(jobs)
    by_name = {job.name: job for job in jobs}
    assert by_name["train-gold"].gpus == run.gold.gpu_count
    assert by_name["train-gold"].processes == run.gold.processes
    assert by_name["results"].kind == "cpu"
    assert set(by_name["results"].after) == {"score-gold-paper"} | {
        f"score-{name}" for name in run.proxies
    }
    # The proxies train on the gold's scores, but not the paper split's
    for name in run.proxies:
        assert by_name[f"train-{name}"].after == ("score-gold",)
    assert "paper" not in by_name["score-gold"].arguments
    # Only a model-parallel model scores on more than one GPU, in one process
    assert all(
        job.processes == 1 for job in jobs if job.arguments[0].startswith("score")
    )
