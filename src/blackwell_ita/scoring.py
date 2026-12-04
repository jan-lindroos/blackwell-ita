import json
import tempfile
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from blackwell_ita.hub import (
    PROVENANCE_KEY,
    download_hub_file,
    hub_file_exists,
    is_current,
    upload_hub_file,
)
from blackwell_ita.models import RewardModel, pointwise_text, truncated_pairwise_text


def pairwise_preference_tensor(
    model: RewardModel,
    prompt: str,
    responses: list[str],
    device: str,
    batch_size: int = 64,
    scored_pairs: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Skew-symmetrised win probabilities, shape (response, response).

    Both presentation orders of every pair are scored, then
    P <- (P + 1 - P^T) / 2 with 1/2 on the diagonal. ``scored_pairs`` limits
    scoring to those unordered pairs and leaves every other entry NaN. A
    Bradley-Terry model scores each response once instead.
    """
    if model.model_type == "bradley_terry":
        return bradley_terry_preference_tensor(
            model, prompt, responses, device, batch_size
        )
    response_count = len(responses)
    if scored_pairs is None:
        scored_pairs = list(combinations(range(response_count), 2))
    index_pairs = [
        ordered_pair
        for first_index, second_index in scored_pairs
        for ordered_pair in [(first_index, second_index), (second_index, first_index)]
    ]
    probabilities = pair_probabilities(
        model,
        [
            (prompt, responses[first_index], responses[second_index])
            for first_index, second_index in index_pairs
        ],
        device,
        batch_size,
    )
    preference_matrix = np.full((response_count, response_count), np.nan)
    np.fill_diagonal(preference_matrix, 0.5)
    for (first_index, second_index), probability in zip(
        index_pairs, probabilities, strict=True
    ):
        preference_matrix[first_index, second_index] = probability
    return (preference_matrix + 1.0 - preference_matrix.T) / 2.0


def pair_probabilities(
    model: RewardModel,
    pairs: list[tuple[str, str, str]],
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Probability the first response wins, shape (pair,), for (prompt, first, second) pairs."""
    pair_texts = [
        truncated_pairwise_text(
            prompt, first_response, second_response, model.tokenizer, model.max_tokens
        )
        for prompt, first_response, second_response in pairs
    ]
    # Length-sorted batches pad to their own longest member
    length_order = sorted(
        range(len(pair_texts)), key=lambda index: len(pair_texts[index])
    )
    probability_batches = []
    with torch.no_grad():
        for start in range(0, len(length_order), batch_size):
            logits = model.score(
                [
                    pair_texts[index]
                    for index in length_order[start : start + batch_size]
                ],
                device,
            )
            probability_batches.append(torch.sigmoid(logits).cpu())
    return torch.cat(probability_batches).float().numpy()[np.argsort(length_order)]


def win_rates_against(
    model: RewardModel,
    prompt: str,
    responses: list[str],
    opponent: str,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Each response's probability of beating ``opponent``, shape (response,).

    Both presentation orders are scored and averaged as in
    ``pairwise_preference_tensor``. A Bradley-Terry model scores each text once.
    """
    if model.model_type == "bradley_terry":
        return bradley_terry_preference_tensor(
            model, prompt, [*responses, opponent], device, batch_size
        )[:-1, -1]
    probabilities = pair_probabilities(
        model,
        [(prompt, response, opponent) for response in responses]
        + [(prompt, opponent, response) for response in responses],
        device,
        batch_size,
    )
    return (
        probabilities[: len(responses)] + 1.0 - probabilities[len(responses) :]
    ) / 2.0


def bradley_terry_preference_tensor(
    model: RewardModel,
    prompt: str,
    responses: list[str],
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Win probabilities sigmoid(r_i - r_j), shape (response, response)."""
    rewards = bradley_terry_rewards(model, prompt, responses, device, batch_size)
    return rewards_to_preferences(rewards)


def rewards_to_preferences(rewards: np.ndarray) -> np.ndarray:
    """Convert (..., response) BT rewards into complementary probabilities.

    Leading axes, such as participants, carry through.
    """
    values = torch.as_tensor(rewards)
    return torch.sigmoid(values[..., :, None] - values[..., None, :]).numpy()


def preferences_to_rewards(preference_tensor: np.ndarray) -> np.ndarray:
    """Invert ``rewards_to_preferences``, recovering rewards up to a constant per leading index."""
    return np.log(preference_tensor / (1.0 - preference_tensor)).mean(axis=-1)


def bradley_terry_rewards(
    model: RewardModel,
    prompt: str,
    responses: list[str],
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Raw scalar rewards, shape (response,)."""
    response_texts = [pointwise_text(prompt, response) for response in responses]
    with torch.no_grad():
        rewards = torch.cat(
            [
                model.score(response_texts[start : start + batch_size], device).cpu()
                for start in range(0, len(response_texts), batch_size)
            ]
        )
    return rewards.float().numpy()


def upload_tensors(
    repository_id: str,
    filename: str,
    tensors: dict[str, np.ndarray],
    prefix: str,
    provenance: dict[str, str],
) -> None:
    """Upload keyed tensors as one npz under ``prefix``, recording ``provenance``."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        local_path = Path(temporary_directory) / filename
        np.savez(
            local_path,
            **tensors,  # pyright: ignore[reportArgumentType]
            **{PROVENANCE_KEY: np.array(json.dumps(provenance))},
        )
        upload_hub_file(repository_id, local_path, prefix)


def download_tensors(
    repository_id: str, filename: str, prefix: str
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Keyed tensors from an npz under ``prefix`` and the provenance it recorded,
    both empty when it does not exist."""
    if not hub_file_exists(repository_id, filename, prefix):
        return {}, {}
    with np.load(download_hub_file(repository_id, filename, prefix)) as saved_tensors:
        tensors = {key: saved_tensors[key] for key in saved_tensors.files}
    provenance = tensors.pop(PROVENANCE_KEY, None)
    return tensors, {} if provenance is None else json.loads(provenance.item())


def score_with_resume[Inputs](
    repository_id: str,
    filename: str,
    prefix: str,
    keyed_inputs: dict[str, Inputs],
    score_one: Callable[[Inputs], np.ndarray],
    provenance: dict[str, str],
    checkpoint_every: int = 10,
) -> dict[str, np.ndarray]:
    """Score every key missing from the hub file, checkpointing as it goes.

    ``provenance`` names the models that score. A file another model scored
    is rescored from scratch rather than added to.
    """
    tensors, recorded = download_tensors(repository_id, filename, prefix)
    if tensors and not is_current(recorded, provenance):
        print(f"{prefix}/{filename} was scored by other models: rescoring it")
        tensors = {}
    missing_keys = [key for key in keyed_inputs if key not in tensors]
    for scored_count, key in enumerate(tqdm(missing_keys, desc=filename), start=1):
        tensors[key] = score_one(keyed_inputs[key])
        if scored_count % checkpoint_every == 0 or scored_count == len(missing_keys):
            upload_tensors(repository_id, filename, tensors, prefix, provenance)
    return {key: tensors[key] for key in keyed_inputs}
