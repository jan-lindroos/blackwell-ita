from itertools import islice

import pandas as pd
import pytest
import torch

from blackwell_ita.data import (
    PreferencePairDataset,
    assign_prompt_splits,
    evaluation_loader,
    length_grouped_batches,
    longest_batch,
    split_batch,
    split_datasets,
    training_batches,
)


def many_prompt_pairs(prompt_count: int) -> pd.DataFrame:
    """Two pairs per prompt, the first response always preferred."""
    return pd.DataFrame(
        {
            "prompt": [f"prompt {index // 2}" for index in range(2 * prompt_count)],
            "response_a": "a",
            "response_b": "b",
            "preference": 1.0,
        }
    )


def test_assign_prompt_splits_is_seventy_fifteen_fifteen_by_prompt():
    split_pairs = assign_prompt_splits(many_prompt_pairs(200))
    prompts_per_split = split_pairs.groupby("split")["prompt"].nunique()
    assert prompts_per_split.to_dict() == {"train": 140, "validation": 30, "test": 30}
    assert split_pairs.groupby("prompt")["split"].nunique().max() == 1
    assert split_pairs.equals(assign_prompt_splits(many_prompt_pairs(200)))


def test_dataset_augmentation_swaps_responses_and_flips_targets():
    pairs = pd.DataFrame(
        {
            "prompt": ["p"],
            "response_a": ["a"],
            "response_b": ["b"],
            "preference": [0.75],
        }
    )
    dataset = PreferencePairDataset(pairs, True)
    assert len(dataset) == 2
    assert dataset[0]["target"].item() == 0.75
    swapped_example = dataset[1]
    assert swapped_example["first_response"] == "b"
    assert swapped_example["second_response"] == "a"
    assert swapped_example["target"].item() == 0.25


def test_split_datasets_augment_only_train():
    split_pairs = assign_prompt_splits(many_prompt_pairs(20))
    datasets_by_split = split_datasets(split_pairs)
    for split_name, dataset in datasets_by_split.items():
        pair_count = int((split_pairs["split"] == split_name).sum())
        expected_count = 2 * pair_count if split_name == "train" else pair_count
        assert len(dataset) == expected_count


def test_length_grouped_batches_cover_every_example_once_and_group_by_length():
    lengths = list(range(1000))
    batches = length_grouped_batches(
        lengths, batch_size=10, seed=0, chunk_batch_count=5
    )
    assert sorted(index for batch in batches for index in batch) == lengths
    # Within a chunk of 50 shuffled examples, a sorted batch spans a narrow range
    mean_batch_span = sum(max(batch) - min(batch) for batch in batches) / len(batches)
    assert mean_batch_span < 250
    assert batches == length_grouped_batches(lengths, 10, seed=0, chunk_batch_count=5)
    assert batches != length_grouped_batches(lengths, 10, seed=1, chunk_batch_count=5)


def length_dataset(example_count: int) -> PreferencePairDataset:
    pairs = pd.DataFrame(
        {
            "prompt": ["p" * (index + 1) for index in range(example_count)],
            "response_a": "a",
            "response_b": "b",
            "preference": 1.0,
        }
    )
    return PreferencePairDataset(pairs, augment_presentation_order=False)


def test_training_batches_resume_exactly_where_an_uninterrupted_run_would_be():
    dataset = length_dataset(7)
    uninterrupted_prompts = [
        batch["prompt"] for batch in islice(training_batches(dataset, 3, 0, 0), 9)
    ]
    resumed_prompts = [
        batch["prompt"] for batch in islice(training_batches(dataset, 3, 0, 4), 5)
    ]
    assert resumed_prompts == uninterrupted_prompts[4:]
    # Two full batches per epoch, the seventh example left out
    assert all(len(prompts) == 3 for prompts in uninterrupted_prompts)
    first_epoch = {prompt for batch in uninterrupted_prompts[:2] for prompt in batch}
    assert len(first_epoch) == 6


def test_split_batch_cuts_equal_consecutive_micro_batches():
    batch = {
        "prompt": ["a", "b", "c", "d"],
        "first_response": ["e", "f", "g", "h"],
        "second_response": ["i", "j", "k", "l"],
        "target": torch.tensor([0.0, 0.25, 0.5, 1.0]),
    }
    first, second = split_batch(batch, 2)  # pyright: ignore[reportArgumentType]
    assert first["prompt"] == ["a", "b"] and second["second_response"] == ["k", "l"]
    assert second["target"].tolist() == [0.5, 1.0]
    with pytest.raises(ValueError):
        split_batch(batch, 3)  # pyright: ignore[reportArgumentType]


def test_longest_batch_and_evaluation_loader_order_by_length():
    dataset = length_dataset(5)
    assert longest_batch(dataset, 2)["prompt"] == ["ppppp", "pppp"]
    assert [batch["prompt"] for batch in evaluation_loader(dataset, 2)] == [
        ["p", "pp"],
        ["ppp", "pppp"],
        ["ppppp"],
    ]


def test_evaluation_loader_can_restrict_to_a_subset():
    dataset = length_dataset(5)
    assert [batch["prompt"] for batch in evaluation_loader(dataset, 2, [4, 0, 2])] == [
        ["p", "ppp"],
        ["ppppp"],
    ]
