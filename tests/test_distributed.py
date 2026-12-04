import os
import socket
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch

# The autouse fixture swaps in a tiny decoder for this module's tests too
from test_models import tiny_backbone, tiny_batch  # noqa: F401
from torch.multiprocessing.spawn import spawn
from torch.utils.data import default_collate

from blackwell_ita import models
from blackwell_ita.batches import PreferencePairDataset
from blackwell_ita.distributed import Placement, choose_strategy, placement_for
from blackwell_ita.models import BradleyTerryRewardModel, PairwisePreferenceModel
from blackwell_ita.training import RewardModelConfiguration, train_until_no_improvement


@pytest.mark.parametrize(
    ("configured", "world_size", "cuda_device_count", "training", "expected"),
    [
        # Any configuration runs on a CPU, for the tests and a laptop
        ("single_gpu", 1, 0, True, "cpu"),
        ("fsdp", 1, 0, True, "cpu"),
        ("model_parallel", 1, 0, False, "cpu"),
        ("single_gpu", 1, 3, True, "single_gpu"),
        # One process on one big GPU needs no sharding
        ("fsdp", 1, 1, True, "single_gpu"),
        ("fsdp", 3, 3, True, "fsdp"),
        ("fsdp", 2, 0, True, "fsdp"),
        # A sharded model scores in one process on one GPU
        ("fsdp", 1, 3, False, "single_gpu"),
        ("model_parallel", 1, 3, True, "model_parallel"),
        ("model_parallel", 1, 3, False, "model_parallel"),
        ("model_parallel", 1, 1, True, "single_gpu"),
    ],
)
def test_strategy_follows_configuration_and_world(
    configured, world_size, cuda_device_count, training, expected
):
    assert (
        choose_strategy(configured, world_size, cuda_device_count, training) == expected
    )


@pytest.mark.parametrize(
    ("configured", "training"),
    [("single_gpu", True), ("model_parallel", True), ("fsdp", False)],
)
def test_several_processes_are_only_for_fsdp_training(configured, training):
    with pytest.raises(ValueError):
        choose_strategy(configured, 3, 3, training)


def test_one_process_needs_no_process_group(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    placement = placement_for("fsdp", training=True)
    assert placement.is_main and not placement.is_distributed
    assert placement.world_size == 1


class ToyScorer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(1, 4), torch.nn.Linear(4, 1)]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers[1](torch.tanh(self.layers[0](features))).squeeze(-1)


class ToyRewardModel(torch.nn.Module):
    """A reward model whose only input is the prompt's length."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.scorer = ToyScorer()

    def batch_logits(self, batch, device):
        lengths = [[len(prompt) / 4] for prompt in batch["prompt"]]
        return self.scorer(torch.tensor(lengths, device=device))

    def compute_loss(self, batch, device):
        return torch.nn.functional.binary_cross_entropy_with_logits(
            self.batch_logits(batch, device), batch["target"].to(device)
        )


def toy_dataset() -> PreferencePairDataset:
    pairs = pd.DataFrame(
        {
            "prompt": ["a", "bbb", "cccccc", "dd"],
            "response_a": ["x"] * 4,
            "response_b": ["y"] * 4,
            "preference": [1.0, 0.0, 0.75, 0.25],
        }
    )
    return PreferencePairDataset(pairs, augment_presentation_order=True)


# Two steps an epoch of the toy dataset
TOY = RewardModelConfiguration(
    name="toy",
    model_type="pairwise",
    encoder_name="none",
    lora_rank=None,
    learning_rate=0.05,
    evaluation_interval_steps=2,
    batch_size=4,
    warmup_steps=1,
    patience=10,
    seed=0,
)


def train_toy(
    model: torch.nn.Module, placement: Placement, max_epochs: int, **overrides
) -> None:
    dataset = toy_dataset()
    train_until_no_improvement(
        **{
            "model": model,
            "configuration": replace(TOY, max_epochs=max_epochs),
            "train_dataset": dataset,
            "validation_loader": [default_collate(dataset.examples)],
            "log_metrics": lambda row: None,
            "placement": placement,
        }
        | overrides
    )


def fsdp_worker(rank: int, world_size: int, port: int, directory: str) -> None:
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    placement = placement_for("fsdp", training=True)
    assert placement.strategy == "fsdp"
    state_path = Path(directory) / "fsdp_state.pt"
    # Stop at step 2, as a job killed then would have, then resume to step 4
    # with a freshly built model, one micro-batch of one pair at a time
    for max_epochs in [1, 2]:
        model = placement.prepare_for_training(ToyRewardModel())
        steps = []
        train_toy(
            model,
            placement,
            max_epochs,
            configuration=replace(TOY, max_epochs=max_epochs, micro_batch_size=1),
            state_path=state_path,
            log_metrics=steps.append,
        )
        assert steps[0]["step"] == 2 * max_epochs - 1
    # A real decoder: its layers shard and its loss and logits match
    from test_models import CharacterTokenizer, tiny_batch, tiny_qwen3

    patch = pytest.MonkeyPatch()
    patch.setattr(
        models.AutoTokenizer,
        "from_pretrained",
        lambda encoder_name: CharacterTokenizer(),
    )
    patch.setattr(
        models.AutoModel,
        "from_pretrained",
        lambda encoder_name, dtype, device_map: tiny_qwen3(encoder_name, dtype),
    )
    outputs = {}
    for model_class in [PairwisePreferenceModel, BradleyTerryRewardModel]:
        model = placement.prepare_for_training(model_class("tiny", 64, None))
        model.compute_loss(tiny_batch(), placement.device).backward()
        outputs[model_class.model_type] = {
            "logits": model.batch_logits(tiny_batch(), placement.device).detach(),
            "state": placement.full_state(model)[0],
        }
    if placement.is_main:
        torch.save(outputs, Path(directory) / "decoder_outputs.pt")
    torch.distributed.destroy_process_group()


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_two_process_fsdp_with_a_resume_matches_one_uninterrupted_process(
    tmp_path,
):
    """Sharded over two processes, two micro-batches each, and interrupted,
    training ends where one process taking whole batches does."""
    spawn(fsdp_worker, args=(2, free_port(), str(tmp_path)), nprocs=2)
    reference_path = tmp_path / "state.pt"
    train_toy(ToyRewardModel(), Placement("cpu"), 2, state_path=reference_path)
    # The last saved state holds the weights and AdamW moments after step 4
    expected = torch.load(reference_path, weights_only=True)
    sharded = torch.load(tmp_path / "fsdp_state.pt", weights_only=True)
    assert sharded["progress"]["step"] == expected["progress"]["step"] == 4
    torch.testing.assert_close(sharded["model"], expected["model"])
    torch.testing.assert_close(
        sharded["optimizer"]["state"], expected["optimizer"]["state"]
    )
    torch.testing.assert_close(sharded["best_model"], expected["best_model"])

    sharded_outputs = torch.load(tmp_path / "decoder_outputs.pt", weights_only=True)
    for model_class in [PairwisePreferenceModel, BradleyTerryRewardModel]:
        model = model_class("tiny", 64, None)
        outputs = sharded_outputs[model_class.model_type]
        with torch.no_grad():
            logits = model.batch_logits(tiny_batch(), "cpu")  # pyright: ignore[reportArgumentType]
        torch.testing.assert_close(outputs["logits"], logits)
        assert set(outputs["state"]) == {name for name, _ in model.named_parameters()}
