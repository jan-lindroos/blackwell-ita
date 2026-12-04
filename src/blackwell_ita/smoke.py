"""Check on the real hardware that a configuration fits and runs.

A few optimizer steps on full-length batches, the way training runs them,
then a save and reload of the resumable training state, then one scoring
batch at full length the way scoring runs it. Records the peak memory on
every GPU and the time each part takes.
"""

import gc
import os
import statistics
import time
from pathlib import Path

import torch

from blackwell_ita.batches import Batch, split_batch
from blackwell_ita.distributed import Placement, choose_strategy, placement_for
from blackwell_ita.models import RewardModel
from blackwell_ita.scoring import bradley_terry_rewards, pair_probabilities
from blackwell_ita.training import (
    RewardModelConfiguration,
    build_model,
    load_training_state,
    optimizer_step,
    save_training_state,
    training_state_directory,
)

COLUMNS = [
    "configuration",
    "phase",
    "strategy",
    "processes",
    "sequences",
    "max_tokens",
    "peak_gib_per_gpu",
    "seconds",
    "state_save_seconds",
    "state_load_seconds",
]
PROMPT = "Should the voting age be lowered to sixteen?"


def check_hardware() -> None:
    """Print what this job step sees, and stop unless CUDA works."""
    # Since Slurm 22.05 a job step only gets the job's CPUs if
    # SRUN_CPUS_PER_TASK passes them on
    print(f"{len(os.sched_getaffinity(0))} CPUs available")
    print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
    print(
        f"cuda available: {torch.cuda.is_available()}, {torch.cuda.device_count()} GPUs"
    )
    # torch is the CUDA 12.6 build; a driver too old for it fails here, clearly
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable: compare the driver with CUDA 12.6")


def filler(max_tokens: int) -> str:
    """A response long enough to be truncated at ``max_tokens`` tokens."""
    return " ".join(["deliberation"] * max_tokens)


def synthetic_batch(size: int, max_tokens: int) -> Batch:
    """``size`` pairs that all fill ``max_tokens``, the worst case for memory."""
    return {
        "prompt": [PROMPT] * size,
        "first_response": [filler(max_tokens)] * size,
        "second_response": [filler(max_tokens)] * size,
        "target": torch.full((size,), 0.75),
    }


def peak_gib(placement: Placement) -> list[float]:
    """This process's peak allocation on each GPU it uses, in GiB."""
    return [
        round(torch.cuda.max_memory_allocated(device) / 2**30, 1)
        for device in placement.cuda_devices
    ]


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_peaks() -> None:
    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(device)


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def smoke_train(
    configuration: RewardModelConfiguration, placement: Placement, steps: int
) -> dict:
    """Peak memory and seconds per step over ``steps`` full-length steps,
    then a save and reload of the training state."""
    accumulation = configuration.gradient_accumulation(placement.world_size)
    part_count = placement.world_size * accumulation
    reset_peaks()
    model = placement.prepare_for_training(build_model(configuration, placement))
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=configuration.learning_rate,
    )
    model.train()
    micro_batches = split_batch(
        synthetic_batch(configuration.batch_size, configuration.max_tokens), part_count
    )[placement.rank * accumulation : (placement.rank + 1) * accumulation]
    step_seconds = []
    for _ in range(steps):
        synchronize()
        started = time.perf_counter()
        optimizer_step(model, optimizer, micro_batches, placement)
        synchronize()
        step_seconds.append(time.perf_counter() - started)
    peaks = [
        peak
        for rank_peaks in placement.gather(peak_gib(placement))
        for peak in rank_peaks
    ]
    state_path = training_state_directory(configuration, "smoke") / "state.pt"
    if placement.is_main:
        state_path.parent.mkdir(parents=True, exist_ok=True)
    placement.barrier()
    started = time.perf_counter()
    save_training_state(
        state_path,
        placement,
        model,
        optimizer,
        None,
        {"identity": "smoke", "step": steps},
    )
    saved = time.perf_counter()
    load_training_state(state_path, placement, model, optimizer, "smoke")
    loaded = time.perf_counter()
    if placement.is_main:
        state_path.unlink()
    del model, optimizer
    free_memory()
    return {
        "phase": "train",
        "processes": placement.world_size,
        "sequences": f"{configuration.batch_size // part_count}x{accumulation}",
        "peak_gib_per_gpu": "/".join(str(peak) for peak in peaks),
        # The first step also allocates and warms up, so leave it out
        "seconds": round(statistics.median(step_seconds[1:] or step_seconds), 2),
        "state_save_seconds": round(saved - started, 1),
        "state_load_seconds": round(loaded - saved, 1),
    }


def smoke_score(configuration: RewardModelConfiguration) -> dict:
    """Peak memory and seconds for one full-length scoring batch, in one process."""
    placement = Placement(
        choose_strategy(
            configuration.strategy, 1, torch.cuda.device_count(), training=False
        )
    )
    reset_peaks()
    model: RewardModel = placement.prepare_for_inference(
        build_model(configuration, placement)
    )
    size = configuration.scoring_batch_size
    synchronize()
    started = time.perf_counter()
    if model.model_type == "bradley_terry":
        bradley_terry_rewards(
            model,
            PROMPT,
            [filler(configuration.max_tokens)] * size,
            placement.device,
            size,
        )
    else:
        response = filler(configuration.max_tokens)
        pair_probabilities(
            model, [(PROMPT, response, response)] * size, placement.device, size
        )
    synchronize()
    seconds = time.perf_counter() - started
    peaks = peak_gib(placement)
    del model
    free_memory()
    return {
        "phase": "score",
        "processes": 1,
        "sequences": str(size),
        "peak_gib_per_gpu": "/".join(str(peak) for peak in peaks),
        "seconds": round(seconds, 2),
        "state_save_seconds": "",
        "state_load_seconds": "",
        "strategy": placement.strategy,
    }


def smoke_test(
    configuration: RewardModelConfiguration, steps: int, output: Path | None
) -> list[dict] | None:
    """Train and score ``configuration`` briefly, appending a row per phase to
    ``output`` as tab-separated values. Returns the rows on rank 0."""
    placement = placement_for(configuration.strategy, training=True)
    common = {
        "configuration": configuration.name,
        "strategy": placement.strategy,
        "max_tokens": configuration.max_tokens,
    }
    rows = [common | smoke_train(configuration, placement, steps)]
    if placement.is_main:
        rows.append(common | smoke_score(configuration))
    placement.barrier()
    if not placement.is_main:
        return None
    if output is not None:
        new_file = not output.exists()
        with output.open("a") as table:
            if new_file:
                table.write("\t".join(COLUMNS) + "\n")
            for row in rows:
                table.write("\t".join(str(row[column]) for column in COLUMNS) + "\n")
    return rows
