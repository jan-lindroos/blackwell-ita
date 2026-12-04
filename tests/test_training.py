import math
from pathlib import Path

import pandas as pd
import pytest
import torch

from blackwell_ita import training
from blackwell_ita.data import PreferencePairDataset
from blackwell_ita.runs import GEMMA_RUN
from blackwell_ita.training import (
    evaluate,
    gradient_accumulation,
    logged_metrics,
    train_until_no_improvement,
)


class ScriptedModel(torch.nn.Module):
    """Validation accuracies follow a script; the weight counts training steps."""

    def __init__(self, validation_accuracies: list[float]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.frozen_weight = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.validation_accuracies = iter(validation_accuracies)

    def compute_loss(self, batch, device):
        # The gradient is -1, so every AdamW step raises the weight
        return -self.weight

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


def test_resuming_from_saved_state_matches_an_uninterrupted_run(tmp_path):
    validation_accuracies = [0.3, 0.5, 0.4, 0.7, 0.7, 0.6]
    uninterrupted_model = ScriptedModel(validation_accuracies)
    uninterrupted_accuracy = run_training(uninterrupted_model)
    state_path = tmp_path / "state.pt"
    saved_steps = []

    def die_after_two_saves(path: Path) -> None:
        saved_steps.append(torch.load(path, weights_only=True)["progress"]["step"])
        if len(saved_steps) == 2:
            raise Interrupted

    with pytest.raises(Interrupted):
        run_training(
            ScriptedModel(validation_accuracies),
            state_path=state_path,
            after_save=die_after_two_saves,
        )
    assert saved_steps == [2, 4]
    # A fresh model, as a requeued job builds, resumes from the file alone
    resumed_model = ScriptedModel(validation_accuracies[2:])
    resumed_steps = []
    resumed_accuracy = run_training(
        resumed_model,
        state_path=state_path,
        log_metrics=lambda row: resumed_steps.append(row["step"]),
    )
    assert resumed_accuracy == uninterrupted_accuracy
    assert resumed_model.weight.item() == uninterrupted_model.weight.item()
    assert resumed_steps[0] == 5


def test_resumable_state_is_also_saved_between_validations(tmp_path, monkeypatch):
    saved_steps = []
    uploaded_steps = []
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
        after_save=lambda path: uploaded_steps.append(
            torch.load(path, weights_only=True)["progress"]["step"]
        ),
    )
    assert saved_steps == [2, 3, 4, 5]
    # Only the validations' states are passed on, to go to the hub
    assert uploaded_steps == [2, 4, 5]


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
    assert training.ensure_trained(GEMMA_RUN.gold, pd.DataFrame(), "prefix").equals(
        saved_metrics
    )


def test_train_until_no_improvement_stops_at_the_step_cap():
    # Accuracy keeps improving, so only the cap ends training, midway through a round
    model = ScriptedModel([0.1, 0.2, 0.3])
    logged_rows = []
    run_training(model, max_steps=5, log_metrics=logged_rows.append)
    assert [row["step"] for row in logged_rows if "train/loss" in row] == list(
        range(1, 6)
    )
    assert sum("early_stopping/loss" in row for row in logged_rows) == 3
