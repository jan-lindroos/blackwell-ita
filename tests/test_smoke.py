import pytest

# The autouse fixture swaps in a tiny decoder and character tokenizer
from test_models import tiny_backbone  # noqa: F401

from blackwell_ita.smoke import COLUMNS, smoke_test
from blackwell_ita.training import RewardModelConfiguration


@pytest.mark.parametrize("model_type", ["pairwise", "bradley_terry"])
def test_smoke_trains_saves_resumes_and_scores_on_the_cpu(
    tmp_path, monkeypatch, model_type
):
    monkeypatch.setenv("BLACKWELL_ITA_STATE_DIR", str(tmp_path / "state"))
    configuration = RewardModelConfiguration(
        name=f"tiny_{model_type}",
        model_type=model_type,
        encoder_name="tiny",
        lora_rank=None,
        learning_rate=1e-3,
        evaluation_interval_steps=10,
        max_tokens=64,
        batch_size=4,
        micro_batch_size=2,
        scoring_batch_size=3,
    )
    output = tmp_path / "smoke.tsv"
    rows = smoke_test(configuration, steps=2, output=output)
    assert rows is not None
    assert [row["phase"] for row in rows] == ["train", "score"]
    assert rows[0]["sequences"] == "2x2"
    lines = output.read_text().splitlines()
    assert lines[0].split("\t") == COLUMNS
    assert len(lines) == 3
    # The state written to check resuming is cleaned up
    assert not list((tmp_path / "state").rglob("*.pt"))
