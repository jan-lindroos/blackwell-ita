import pytest

from blackwell_ita.habermas import DATA_PREFIX
from blackwell_ita.models import REWARD_MODEL_CLASSES
from blackwell_ita.runs import GEMMA_RUN, QWEN_RUN, RUNS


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
