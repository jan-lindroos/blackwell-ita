import json
import math
from dataclasses import replace

import pandas as pd
import pytest
import torch

# The autouse fixture swaps in a tiny decoder and character tokenizer
from test_models import tiny_backbone  # noqa: F401

from blackwell_ita import training
from blackwell_ita.data import PreferencePairDataset
from blackwell_ita.distributed import Placement
from blackwell_ita.hub import UNRECORDED
from blackwell_ita.runs import GEMMA_RUN, QWEN_RUN
from blackwell_ita.training import (
    RewardModelConfiguration,
    ensure_trained,
    evaluate,
    gradient_accumulation,
    load_trained,
    logged_metrics,
    train_until_no_improvement,
    trained_identity,
    training_key,
)


class ScriptedModel(torch.nn.Module):
    """Validation accuracies follow a script; the weight counts training steps."""

    def __init__(self, validation_accuracies: list[float]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.frozen_weight = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.validation_accuracies = iter(validation_accuracies)

    def compute_loss(self, batch, device):
        # The gradient is negative, so every AdamW step raises the weight. Its
        # size is random, as dropout makes it, so resuming must restore the
        # random number generator to match
        return -self.weight * (1 + torch.rand(()))

    def batch_logits(self, batch, device):
        accuracy = next(self.validation_accuracies)
        if math.isnan(accuracy):
            return batch["target"] * float("nan")
        correct_count = round(accuracy * len(batch["target"]))
        signs = torch.tensor(
            [1.0] * correct_count + [-1.0] * (len(batch["target"]) - correct_count)
        )
        return signs


def validation_batch() -> dict:
    return {"target": torch.ones(10)}


def tiny_train_dataset() -> PreferencePairDataset:
    pairs = pd.DataFrame(
        {
            "prompt": ["p", "longer prompt", "q"],
            "response_a": ["a", "b", "c"],
            "response_b": ["d", "e", "f"],
            "preference": [1.0, 0.0, 0.5],
        }
    )
    return PreferencePairDataset(pairs, augment_presentation_order=False)


def run_training(model: torch.nn.Module, **overrides) -> float:
    return train_until_no_improvement(
        **{
            "model": model,
            "train_dataset": tiny_train_dataset(),
            "validation_loader": [validation_batch()],
            "batch_size": 2,
            "learning_rate": 0.1,
            "warmup_steps": 1,
            "steps_per_round": 2,
            "patience": 2,
            "seed": 0,
            "log_metrics": lambda row: None,
        }
        | overrides
    )


def test_train_until_no_improvement_restores_the_best_trainable_weights():
    # Round 3 regresses and round 4 recovers; rounds 5 and 6 exhaust patience
    model = ScriptedModel([0.3, 0.5, 0.4, 0.7, 0.7, 0.6])
    weights_after_each_round = []
    logged_rows = []

    def log_metrics(row: dict) -> None:
        logged_rows.append(row)
        if "early_stopping/loss" in row:
            weights_after_each_round.append(model.weight.item())

    run_training(model, log_metrics=log_metrics)
    assert len(weights_after_each_round) == 6
    assert model.weight.item() == weights_after_each_round[3]
    assert [row["step"] for row in logged_rows if "train/loss" in row] == list(
        range(1, 13)
    )


def test_train_until_no_improvement_raises_when_validation_is_never_finite():
    with pytest.raises(RuntimeError):
        run_training(ScriptedModel([float("nan")] * 2))


class Interrupted(Exception):
    pass


def interrupt_after_two_saves(monkeypatch, saved_steps: list[int]) -> None:
    save_training_state = training.save_training_state

    def save_then_maybe_die(path, *arguments):
        save_training_state(path, *arguments)
        saved_steps.append(arguments[-1]["step"])
        if len(saved_steps) == 2:
            raise Interrupted

    monkeypatch.setattr(training, "save_training_state", save_then_maybe_die)


def test_resuming_from_saved_state_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    validation_accuracies = [0.3, 0.5, 0.4, 0.7, 0.7, 0.6]
    uninterrupted_model = ScriptedModel(validation_accuracies)
    torch.manual_seed(0)
    uninterrupted_accuracy = run_training(uninterrupted_model)
    state_path = tmp_path / "state.pt"
    saved_steps = []
    with monkeypatch.context() as patch:
        interrupt_after_two_saves(patch, saved_steps)
        torch.manual_seed(0)
        with pytest.raises(Interrupted):
            run_training(
                ScriptedModel(validation_accuracies),
                state_path=state_path,
                state_identity="a",
            )
    assert saved_steps == [2, 4]
    # A fresh model, as a requeued job builds, resumes from the file alone,
    # random number generators included
    resumed_model = ScriptedModel(validation_accuracies[2:])
    resumed_steps = []
    torch.manual_seed(1)
    resumed_accuracy = run_training(
        resumed_model,
        state_path=state_path,
        state_identity="a",
        log_metrics=lambda row: resumed_steps.append(row["step"]),
    )
    assert resumed_accuracy == uninterrupted_accuracy
    assert resumed_model.weight.item() == uninterrupted_model.weight.item()
    assert resumed_steps[0] == 5


def test_state_saved_with_other_settings_is_discarded(tmp_path, monkeypatch, capsys):
    state_path = tmp_path / "state.pt"
    with monkeypatch.context() as patch:
        interrupt_after_two_saves(patch, [])
        with pytest.raises(Interrupted):
            run_training(
                ScriptedModel([0.1, 0.2]), state_path=state_path, state_identity="a"
            )
    steps = []
    run_training(
        ScriptedModel([0.1, 0.2, 0.3]),
        state_path=state_path,
        state_identity="b",
        max_steps=6,
        log_metrics=lambda row: steps.append(row["step"]),
    )
    assert steps[0] == 1
    assert f"discarding {state_path}" in capsys.readouterr().out
    assert torch.load(state_path, weights_only=True)["progress"]["identity"] == "b"


def test_resumable_state_is_also_saved_between_validations(tmp_path, monkeypatch):
    saved_steps = []
    save_training_state = training.save_training_state

    def record_save(path, placement, model, optimizer, best_state, progress):
        saved_steps.append(progress["step"])
        save_training_state(path, placement, model, optimizer, best_state, progress)

    monkeypatch.setattr(training, "save_training_state", record_save)
    run_training(
        ScriptedModel([0.1, 0.2, 0.3]),
        max_steps=5,
        checkpoint_interval_steps=3,
        state_path=tmp_path / "state.pt",
    )
    assert saved_steps == [2, 3, 4, 5]


class MeanTargetModel(torch.nn.Module):
    """Its loss pulls one weight towards each pair's target."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def compute_loss(self, batch, device):
        return ((self.weight - batch["target"]) ** 2).mean()

    def batch_logits(self, batch, device):
        return self.weight.detach().expand(len(batch["target"]))


def four_pair_dataset() -> PreferencePairDataset:
    pairs = pd.DataFrame(
        {
            "prompt": ["a", "bb", "ccc", "dddd"],
            "response_a": ["x"] * 4,
            "response_b": ["y"] * 4,
            "preference": [1.0, 0.0, 0.5, 0.25],
        }
    )
    return PreferencePairDataset(pairs, augment_presentation_order=True)


@pytest.mark.parametrize("micro_batch_size", [1, 2])
def test_gradient_accumulation_matches_one_whole_batch(micro_batch_size):
    weights = []
    for micro_batch in [None, micro_batch_size]:
        model = MeanTargetModel()
        run_training(
            model,
            train_dataset=four_pair_dataset(),
            batch_size=4,
            micro_batch_size=micro_batch,
            max_steps=4,
            patience=10,
            steps_per_round=4,
        )
        weights.append(model.weight.item())
    assert weights[0] == pytest.approx(weights[1], abs=1e-6)


def test_a_batch_that_does_not_split_into_micro_batches_is_rejected():
    with pytest.raises(ValueError):
        gradient_accumulation(12, 5, 1)
    assert gradient_accumulation(12, 2, 3) == 2
    assert gradient_accumulation(8, 1, 1) == 8
    assert gradient_accumulation(12, None, 3) == 1


class FixedLogitModel(torch.nn.Module):
    def batch_logits(self, batch, device):
        return torch.tensor([2.0, -3.0, 1.0, 1.0, -1.0])


def test_evaluate_counts_only_decisive_pairs():
    batch = {"target": torch.tensor([1.0, 0.0, 0.5, 0.25, 0.75])}
    metrics = evaluate(
        FixedLogitModel(),  # pyright: ignore[reportArgumentType]
        [batch],  # pyright: ignore[reportArgumentType]
        "cpu",
    )
    # The tie is not decisive; of the other four, the last two are predicted wrong
    assert metrics["decisive_count"] == 4
    assert metrics["decisive_accuracy"] == 0.5
    assert metrics["loss"] == pytest.approx(
        torch.nn.functional.binary_cross_entropy_with_logits(
            torch.tensor([2.0, -3.0, 1.0, 1.0, -1.0]),
            torch.tensor([1.0, 0.0, 0.5, 0.25, 0.75]),
        ).item()
    )


def test_logged_metrics_keys_loss_and_accuracy_by_split():
    metrics = {"loss": 0.5, "decisive_accuracy": 0.8, "decisive_count": 10}
    assert logged_metrics("test", metrics) == {
        "test/loss": 0.5,
        "test/decisive_accuracy": 0.8,
    }


def test_ensure_trained_skips_training_when_the_checkpoint_is_on_the_hub(monkeypatch):
    saved_metrics = pd.DataFrame({"split": ["test"]})
    monkeypatch.setattr(training, "hub_file_exists", lambda *arguments: True)
    monkeypatch.setattr(
        training, "read_hub_dataframe", lambda *arguments: saved_metrics
    )

    def fail_training(*arguments):
        raise AssertionError("training ran although the checkpoint exists")

    monkeypatch.setattr(training, "train_reward_model", fail_training)
    assert training.ensure_trained(GEMMA_RUN.gold, pd.DataFrame(), "prefix", {}).equals(
        saved_metrics
    )


def metrics_recording(monkeypatch, provenance: dict[str, str] | None) -> None:
    metrics = pd.DataFrame({"split": ["test"]})
    if provenance is not None:
        metrics.attrs["provenance"] = json.dumps(provenance)
    monkeypatch.setattr(training, "hub_file_exists", lambda *arguments: True)
    monkeypatch.setattr(training, "read_hub_dataframe", lambda *arguments: metrics)


def test_a_model_is_current_only_for_its_settings_and_labels(monkeypatch):
    proxy = QWEN_RUN.proxies[0]
    key = training_key(proxy, {"gold": "g1"})
    metrics_recording(monkeypatch, {proxy.name: f"{key}-digest"})
    assert trained_identity(proxy, "prefix", {"gold": "g1"}) == f"{key}-digest"
    # A retrained gold, or another learning rate, makes it stale
    assert trained_identity(proxy, "prefix", {"gold": "g2"}) is None
    assert (
        trained_identity(replace(proxy, learning_rate=1.0), "prefix", {"gold": "g1"})
        is None
    )
    # How the job runs is not what the model learns
    assert (
        trained_identity(replace(proxy, micro_batch_size=2), "prefix", {"gold": "g1"})
        == f"{key}-digest"
    )


def test_a_model_from_before_identities_is_current_only_with_sources_like_it(
    monkeypatch,
):
    proxy = QWEN_RUN.proxies[0]
    metrics_recording(monkeypatch, None)
    assert trained_identity(proxy, "prefix", {"gold": UNRECORDED}) == UNRECORDED
    assert trained_identity(proxy, "prefix", {"gold": "g1"}) is None


def test_train_until_no_improvement_stops_at_the_step_cap():
    # Accuracy keeps improving, so only the cap ends training, midway through a round
    model = ScriptedModel([0.1, 0.2, 0.3])
    logged_rows = []
    run_training(model, max_steps=5, log_metrics=logged_rows.append)
    assert [row["step"] for row in logged_rows if "train/loss" in row] == list(
        range(1, 6)
    )
    assert sum("early_stopping/loss" in row for row in logged_rows) == 3


class OfflineWandbRun:
    def define_metric(self, *arguments, **keywords):
        pass

    def log(self, row):
        pass

    def finish(self):
        pass


def test_a_trained_model_carries_its_identity_to_whatever_loads_it(
    offline_local_hub, tmp_path, monkeypatch
):
    monkeypatch.setenv("BLACKWELL_ITA_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(training.wandb, "init", lambda **keywords: OfflineWandbRun())
    configuration = RewardModelConfiguration(
        name="tiny",
        model_type="pairwise",
        encoder_name="tiny",
        lora_rank=None,
        learning_rate=1e-3,
        evaluation_interval_steps=2,
        max_tokens=64,
        batch_size=2,
        max_epochs=1,
    )
    pairs = pd.DataFrame(
        {
            "split": ["train"] * 4 + ["validation", "test"] * 2,
            "prompt": list("abcdefgh"),
            "response_a": ["x"] * 8,
            "response_b": ["y"] * 8,
            "preference": [1.0, 0.0] * 4,
        }
    )
    sources = {"gold": "g1"}
    ensure_trained(configuration, pairs, "prefix", sources)
    identity = trained_identity(configuration, "prefix", sources)
    assert identity is not None
    assert identity.startswith(training_key(configuration, sources) + "-")
    assert (
        load_trained(configuration, "prefix", Placement("cpu"), identity).identity
        == identity
    )
    with pytest.raises(RuntimeError, match="retrain"):
        load_trained(configuration, "prefix", Placement("cpu"), "another")
    # The state is gone once the checkpoint is safe
    assert not (tmp_path / "state").joinpath("prefix", "tiny").exists()
