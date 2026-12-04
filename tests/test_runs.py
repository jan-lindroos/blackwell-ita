from dataclasses import replace

import pytest

from blackwell_ita.habermas import DATA_PREFIX
from blackwell_ita.models import REWARD_MODEL_CLASSES
from blackwell_ita.runs import (
    CONFIGURATIONS,
    GEMMA_RUN,
    QWEN_RUN,
    RUNS,
    smoke_jobs,
    stage_jobs,
)


def test_runs_are_keyed_by_name():
    assert all(name == run.name for name, run in RUNS.items())


def test_configurations_have_unique_names_and_known_model_types():
    configurations = [
        configuration
        for run in RUNS.values()
        for configuration in [run.gold, *run.proxies]
    ]
    names = [configuration.name for configuration in configurations]
    assert len(names) == len(set(names))
    assert {configuration.model_type for configuration in configurations} <= set(
        REWARD_MODEL_CLASSES
    )


def test_runs_keep_their_files_under_prefixes_of_their_own():
    prefixes = [
        prefix
        for run in RUNS.values()
        for prefix in [run.gold_prefix, run.selector_prefix]
    ]
    assert len(prefixes) == len(set(prefixes))
    # Score files share the dataset repository with the human data
    assert [run.name for run in RUNS.values() if run.gold_prefix == DATA_PREFIX] == [
        GEMMA_RUN.name
    ]


def test_every_run_selects_its_grids_with_one_of_its_proxies():
    for run in RUNS.values():
        assert run.proxy(run.main_proxy).name == run.main_proxy


def test_an_unknown_proxy_names_the_known_ones():
    with pytest.raises(KeyError, match="qwen3_4b_pairwise"):
        GEMMA_RUN.proxy("llama3_1b_pairwise")


def test_the_gemma_run_keeps_its_original_hub_names():
    assert (GEMMA_RUN.gold_prefix, GEMMA_RUN.selector_prefix) == (
        "habermas-gold",
        "habermas-selector",
    )
    assert GEMMA_RUN.gold.checkpoint_filename == "gemma4_31b_pairwise_lora.pt"
    assert [proxy.name for proxy in GEMMA_RUN.proxies] == [
        "qwen3_4b_bradley_terry",
        "qwen3_4b_pairwise",
    ]


def test_the_qwen_run_fully_fine_tunes_a_qwen_gold_and_llama_proxies():
    assert QWEN_RUN.gold.encoder_name == "Qwen/Qwen3-4B-Instruct-2507"
    assert QWEN_RUN.gold.model_type == "pairwise"
    assert {proxy.encoder_name for proxy in QWEN_RUN.proxies} == {
        "meta-llama/Llama-3.2-1B-Instruct"
    }
    assert {proxy.model_type for proxy in QWEN_RUN.proxies} == {
        "bradley_terry",
        "pairwise",
    }
    assert all(
        configuration.lora_rank is None
        for configuration in [QWEN_RUN.gold, *QWEN_RUN.proxies]
    )


def test_every_batch_splits_evenly_on_the_gpus_its_job_asks_for():
    for configuration in CONFIGURATIONS.values():
        accumulation = configuration.gradient_accumulation(configuration.processes)
        assert (
            configuration.micro_batch_size or 1
        ) * accumulation * configuration.processes == configuration.batch_size
        # A Sulis A100 node has three GPUs
        assert 1 <= configuration.gpu_count <= 3


def test_the_placements_match_the_memory_plan():
    assert GEMMA_RUN.gold.sharding == "model_parallel"
    assert GEMMA_RUN.gold.batch_size == 8
    assert GEMMA_RUN.gold.gradient_accumulation(1) == 8
    assert {proxy.sharding for proxy in GEMMA_RUN.proxies} == {"fsdp"}
    assert QWEN_RUN.gold.sharding == "fsdp"
    assert {(proxy.sharding, proxy.gpu_count) for proxy in QWEN_RUN.proxies} == {
        ("none", 1)
    }


def test_a_configuration_that_cannot_split_its_batch_fails_at_definition():
    with pytest.raises(ValueError):
        replace(QWEN_RUN.gold, micro_batch_size=5)
    with pytest.raises(ValueError):
        replace(QWEN_RUN.gold, sharding="none")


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
        f"score-{proxy.name}" for proxy in run.proxies
    }
    # The proxies train on the gold's scores, but not the paper split's
    for proxy in run.proxies:
        assert by_name[f"train-{proxy.name}"].after == ("score-gold",)
    assert "paper" not in by_name["score-gold"].arguments
    # Only a model-parallel model scores on more than one GPU, in one process
    assert all(
        job.processes == 1 for job in jobs if job.arguments[0].startswith("score")
    )


def test_the_job_line_is_what_submit_sh_reads():
    job = stage_jobs(QWEN_RUN)[1]
    assert job.line() == (
        "score-gold train-gold gpu 1 1 24:00:00"
        " score-gold --run qwen --split test validation train"
    )
    assert len(smoke_jobs()) == len(CONFIGURATIONS)
    assert all(job.hours == 1 and job.kind == "smoke" for job in smoke_jobs())
