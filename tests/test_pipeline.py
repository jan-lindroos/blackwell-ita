import numpy as np
import pandas as pd
import pytest

from blackwell_ita import pipeline


def test_read_complete_tensors_names_the_command_that_fills_the_gap(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "download_tensors",
        lambda *arguments: ({"q1": np.zeros(1), "q3": np.ones(1)}, {"gold": "a"}),
    )
    assert list(
        pipeline.read_complete_tensors(
            "gold_test.npz", "prefix", ["q3"], "x", {"gold": "a"}
        )
    ) == ["q3"]
    with pytest.raises(pipeline.MissingInputError, match="1 of 2 pools.*score-gold"):
        pipeline.read_complete_tensors(
            "gold_test.npz",
            "prefix",
            ["q1", "q2"],
            "score-gold --run gemma",
            {"gold": "a"},
        )
    # Scores from a gold since retrained are not used, however complete
    with pytest.raises(pipeline.MissingInputError, match="other models"):
        pipeline.read_complete_tensors(
            "gold_test.npz", "prefix", ["q3"], "x", {"gold": "b"}
        )


def test_require_on_hub_names_the_missing_file(monkeypatch):
    monkeypatch.setattr(pipeline, "hub_file_exists", lambda *arguments: False)
    with pytest.raises(pipeline.MissingInputError, match="prefix/groups.parquet"):
        pipeline.require_on_hub("repository", "groups.parquet", "prefix", "data")


def test_only_the_gold_metrics_table_is_shared_across_splits():
    assert pipeline.result_filename("gold_metrics", "paper") == "gold_metrics.parquet"
    assert (
        pipeline.result_filename("regret_summary", "paper")
        == "regret_summary_paper.parquet"
    )


def test_interval_text_formats_mean_and_interval():
    summary = pd.DataFrame(
        {"value": [0.12345], "interval_low": [0.1], "interval_high": [0.2]}
    )
    assert pipeline.interval_text(summary).tolist() == ["0.123 [0.100, 0.200]"]


def welfare_values(value: float) -> dict[str, float]:
    return {f"{welfare}_welfare": value for welfare in pipeline.WELFARES}


def test_results_summary_has_a_section_per_table():
    bootstrap_row = {"value": 0.1, "interval_low": 0.0, "interval_high": 0.2}
    tables = {
        "gold_metrics": pd.DataFrame(
            [
                {
                    "split": "test",
                    "loss": 0.6,
                    "decisive_accuracy": 0.7,
                    "decisive_count": 10,
                }
            ]
        ),
        "proxy_quality": pd.DataFrame(
            [{"proxy": "proxy", "model_error": 0.1, "accuracy": 0.8}]
        ),
        "regret_summary": pd.DataFrame(
            [
                {"selector": "gold", "method": "blackwell", "welfare": welfare}
                | bootstrap_row
                for welfare in pipeline.WELFARES
            ]
        ),
        "paired_gaps": pd.DataFrame(
            [{"selector": "gold", "baseline": "uniform", "welfare": "nash"}]
        ).assign(**bootstrap_row),
        "pool_sizes": pd.DataFrame(
            [{"pool_size": 4, "method": "uniform"} | welfare_values(0.5)]
        ),
        "targeting": pd.DataFrame(
            [{"level": "mixed", "method": "uniform"} | welfare_values(0.5)]
        ),
    }
    summary = pipeline.results_summary(tables, "proxy")
    assert summary.count("## ") == 6
    assert "0.100 [0.000, 0.200]" in summary
    assert "pool size, proxy selecting" in summary
