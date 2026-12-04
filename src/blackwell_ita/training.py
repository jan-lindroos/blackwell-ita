import math
import os
import shutil
import uuid
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wandb
from tqdm.auto import tqdm

from blackwell_ita.data import (
    Batch,
    PreferencePairDataset,
    evaluation_loader,
    full_batches_per_epoch,
    longest_batch,
    split_batch,
    split_datasets,
    training_batches,
)
from blackwell_ita.distributed import (
    SHARDINGS,
    Placement,
    gradient_norm,
    placement_for,
)
from blackwell_ita.hub import (
    REWARD_MODELS_REPOSITORY,
    download_hub_file,
    hub_file_exists,
    local_hub,
    read_hub_dataframe,
    upload_dataframe,
    upload_hub_file,
)
from blackwell_ita.models import (
    REWARD_MODEL_CLASSES,
    RewardModel,
    load_reward_model,
    save_reward_model,
)

WANDB_PROJECT = "blackwell-ita-reward-models"
STATE_DIRECTORY_VARIABLE = "BLACKWELL_ITA_STATE_DIR"


@dataclass(frozen=True)
class RewardModelConfiguration:
    """Everything that identifies one trained reward model.

    ``batch_size`` pairs make one optimizer step, whatever the hardware:
    each of the processes takes an equal share, in micro-batches of
    ``micro_batch_size`` (the whole share when None), and accumulates
    gradients over them. ``sharding`` and ``gpu_count`` say how the training
    job runs (see ``distributed``); ``gpu_count`` is also what the Slurm job
    asks for. ``checkpoint_interval_steps`` saves resumable state between
    validations too; it is always saved at each validation.
    """

    name: str
    model_type: str
    encoder_name: str
    lora_rank: int | None
    learning_rate: float
    evaluation_interval_steps: int
    max_tokens: int = 4096
    batch_size: int = 12
    warmup_steps: int = 100
    early_stopping_pair_count: int = 4000
    patience: int = 1
    max_epochs: int | None = None
    seed: int = 1810
    gradient_checkpointing: bool = True
    micro_batch_size: int | None = None
    sharding: str = "none"
    gpu_count: int = 1
    scoring_batch_size: int = 64
    checkpoint_interval_steps: int | None = None

    def __post_init__(self) -> None:
        if self.sharding not in SHARDINGS:
            raise ValueError(f"{self.name}: unknown sharding {self.sharding!r}")
        if self.sharding == "none" and self.gpu_count != 1:
            raise ValueError(f"{self.name}: sharding none trains on one GPU")
        # Fail at import, not on the cluster
        self.gradient_accumulation(self.processes)

    @property
    def processes(self) -> int:
        """Training processes: one per GPU under FSDP, otherwise one."""
        return self.gpu_count if self.sharding == "fsdp" else 1

    def gradient_accumulation(self, world_size: int) -> int:
        """Micro-batches each process accumulates per optimizer step."""
        return gradient_accumulation(self.batch_size, self.micro_batch_size, world_size)

    @property
    def checkpoint_filename(self) -> str:
        """Checkpoint filename on the hub."""
        return f"{self.name}.pt"

    @property
    def training_state_filename(self) -> str:
        """Resumable mid-training state filename, locally and on the hub."""
        return f"{self.name}_resume_state.pt"

    @property
    def metrics_filename(self) -> str:
        """Validation and test metrics filename on the hub."""
        return f"{self.name}_metrics.parquet"


def gradient_accumulation(
    batch_size: int, micro_batch_size: int | None, world_size: int
) -> int:
    """Micro-batches each of ``world_size`` processes takes from a batch.

    Without ``micro_batch_size`` each process takes its share in one.
    """
    if micro_batch_size is None:
        micro_batch_size = max(1, batch_size // world_size)
    accumulation, remainder = divmod(batch_size, micro_batch_size * world_size)
    if remainder or accumulation == 0:
        raise ValueError(
            f"a batch of {batch_size} does not split into micro-batches"
            f" of {micro_batch_size} on {world_size} processes"
        )
    return accumulation


def evaluate(
    model: RewardModel,
    data_loader: Iterable[Batch],
    device: str,
) -> dict[str, float]:
    """Mean loss and decisive-pair accuracy, with the decisive pair count.

    A pair is decisive when its labelled target is at most 0.25 or at least
    0.75. Accuracy thresholds the logit at zero.
    """
    model.eval()
    logit_batches, target_batches = [], []
    with torch.no_grad():
        for batch in data_loader:
            logit_batches.append(model.batch_logits(batch, device).cpu())
            target_batches.append(batch["target"])
    logits = torch.cat(logit_batches)
    targets = torch.cat(target_batches)
    decisive = (targets <= 0.25) | (targets >= 0.75)
    correct = (logits > 0) == (targets > 0.5)
    return {
        "loss": torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets
        ).item(),
        "decisive_accuracy": correct[decisive].float().mean().item(),
        "decisive_count": int(decisive.sum().item()),
    }


def logged_metrics(split_name: str, metrics: dict[str, float]) -> dict[str, float]:
    """Loss and decisive accuracy as wandb keys under ``split_name/``."""
    return {
        f"{split_name}/{metric_name}": metrics[metric_name]
        for metric_name in ("loss", "decisive_accuracy")
    }


def optimizer_step(
    model: RewardModel,
    optimizer: torch.optim.Optimizer,
    micro_batches: list[Batch],
    placement: Placement,
) -> tuple[float, float]:
    """One optimizer step over this process's micro-batches.

    Each micro-batch's mean loss is divided by their count, and FSDP
    averages the gradients over processes, so with equal micro-batches the
    gradient is that of the mean loss over the whole batch. Returns that
    mean loss and the gradient norm.
    """
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros(())
    for micro_batch in micro_batches:
        loss = model.compute_loss(micro_batch, placement.device) / len(micro_batches)
        loss.backward()
        total_loss = total_loss + loss.detach().cpu()
    norm = gradient_norm(
        [parameter for parameter in model.parameters() if parameter.requires_grad]
    )
    optimizer.step()
    return placement.mean(total_loss), norm


def save_training_state(
    path: Path,
    placement: Placement,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    best_state: dict[str, torch.Tensor] | None,
    progress: dict,
) -> None:
    """Write everything needed to resume to ``path``, from rank 0.

    The weights and optimizer state are gathered whole, so the run can
    resume on any number of GPUs. The file is replaced atomically, so a job
    killed mid-write leaves the previous state intact. Collective.
    """
    model_state, optimizer_state = placement.full_state(model, optimizer)
    if placement.is_main:
        partial_path = path.with_name(path.name + ".partial")
        torch.save(
            {
                "model": model_state,
                "optimizer": optimizer_state,
                "best_model": best_state,
                "progress": progress,
            },
            partial_path,
        )
        os.replace(partial_path, path)
    placement.barrier()


def load_training_state(
    path: Path | None,
    placement: Placement,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> tuple[dict | None, dict[str, torch.Tensor] | None]:
    """Load the state at ``path`` into the model and optimizer, if it exists.

    Returns the progress (on every rank) and the best weights (on rank 0),
    both None when there is nothing to resume. Collective.
    """
    saved_state = (
        torch.load(path, map_location="cpu", weights_only=True)
        if placement.is_main and path is not None and path.exists()
        else None
    )
    progress = placement.broadcast(
        None if saved_state is None else saved_state["progress"]
    )
    if progress is None:
        return None, None
    placement.load_full_state(
        model,
        saved_state["model"] if saved_state is not None else {},
        optimizer,
        saved_state["optimizer"] if saved_state is not None else {},
    )
    return progress, None if saved_state is None else saved_state["best_model"]


def train_until_no_improvement(
    model: RewardModel,
    train_dataset: PreferencePairDataset,
    validation_loader: Iterable[Batch],
    batch_size: int,
    learning_rate: float,
    warmup_steps: int,
    steps_per_round: int,
    patience: int,
    seed: int,
    log_metrics: Callable[[dict], None],
    placement: Placement | None = None,
    micro_batch_size: int | None = None,
    state_path: Path | None = None,
    checkpoint_interval_steps: int | None = None,
    after_save: Callable[[Path], None] | None = None,
    max_steps: int | None = None,
) -> float:
    """Train, validating every ``steps_per_round`` steps, until ``patience``
    validations pass without a new best decisive accuracy, or ``max_steps``
    steps are taken. Restores the best trainable weights and returns the
    best accuracy.

    Every step is one ``batch_size`` batch, split over the processes and
    their micro-batches. With ``state_path``, resumable state is saved there
    at each validation and every ``checkpoint_interval_steps``; after each
    validation's save it is passed to ``after_save``, to upload it. A state
    already there is resumed from, continuing exactly as an uninterrupted
    run would. Without ``placement`` it trains on the CPU.
    """
    if placement is None:
        placement = Placement("cpu")
    accumulation = gradient_accumulation(
        batch_size, micro_batch_size, placement.world_size
    )
    part_count = placement.world_size * accumulation
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda scheduler_step: min(1.0, (scheduler_step + 1) / warmup_steps)
    )
    # Fail in the first minute, not hours in, if the worst micro-batch does
    # not fit. Gradient checkpointing only engages in training mode
    model.train()
    model.compute_loss(
        longest_batch(train_dataset, batch_size // part_count), placement.device
    ).backward()
    optimizer.zero_grad(set_to_none=True)
    progress, best_state = load_training_state(state_path, placement, model, optimizer)
    if progress is None:
        progress = {
            "step": 0,
            "best_validation_accuracy": float("-inf"),
            "rounds_without_improvement": 0,
        }
    else:
        scheduler.load_state_dict(progress["scheduler"])
    step = progress["step"]
    best_validation_accuracy = progress["best_validation_accuracy"]
    rounds_without_improvement = progress["rounds_without_improvement"]
    batches = training_batches(train_dataset, batch_size, seed, start_step=step)
    progress_bar = tqdm(
        total=max_steps, initial=step, desc="steps", disable=not placement.is_main
    )
    model.train()
    while rounds_without_improvement < patience and (
        max_steps is None or step < max_steps
    ):
        micro_batches = split_batch(next(batches), part_count)[
            placement.rank * accumulation : (placement.rank + 1) * accumulation
        ]
        loss, norm = optimizer_step(model, optimizer, micro_batches, placement)
        scheduler.step()
        step += 1
        progress_bar.update()
        log_metrics(
            {
                "step": step,
                "train/loss": loss,
                "train/gradient_norm": norm,
                "train/learning_rate": scheduler.get_last_lr()[0],
            }
        )
        validates = step % steps_per_round == 0 or step == max_steps
        if validates:
            # Free the gradients first: on a 4B fp32 model they are 15 GiB
            optimizer.zero_grad(set_to_none=True)
            # Rank 0's verdict for all, so no rank can take another branch
            # around the collective below over a rounding difference
            validation_metrics = placement.broadcast(
                evaluate(model, validation_loader, placement.device)
            )
            model.train()
            log_metrics(
                {"step": step} | logged_metrics("early_stopping", validation_metrics)
            )
            validation_accuracy = validation_metrics["decisive_accuracy"]
            if (
                math.isfinite(validation_metrics["loss"])
                and validation_accuracy > best_validation_accuracy
            ):
                best_validation_accuracy = validation_accuracy
                rounds_without_improvement = 0
                best_state, _ = placement.full_state(model)
            else:
                # A NaN validation loss lands here too, so divergence exhausts patience
                rounds_without_improvement += 1
        if state_path is not None and (
            validates
            or (
                checkpoint_interval_steps is not None
                and step % checkpoint_interval_steps == 0
            )
        ):
            save_training_state(
                state_path,
                placement,
                model,
                optimizer,
                best_state,
                {
                    "step": step,
                    "best_validation_accuracy": best_validation_accuracy,
                    "rounds_without_improvement": rounds_without_improvement,
                    "scheduler": scheduler.state_dict(),
                },
            )
            if validates and after_save is not None and placement.is_main:
                after_save(state_path)
    progress_bar.close()
    if not math.isfinite(best_validation_accuracy):
        raise RuntimeError("no validation loss was finite")
    placement.load_full_state(model, best_state or {})
    return best_validation_accuracy


def train_reward_model(
    configuration: RewardModelConfiguration,
    pairs: pd.DataFrame,
    placement: Placement,
    log_metrics: Callable[[dict], None],
    state_path: Path | None = None,
    after_save: Callable[[Path], None] | None = None,
) -> tuple[RewardModel, dict[str, torch.Tensor], pd.DataFrame]:
    """Train on the train split, early stop on validation, evaluate on test.

    Returns the model, its best trainable weights (whole on rank 0, empty
    elsewhere) and its validation and test metrics.
    """
    torch.manual_seed(configuration.seed)
    datasets_by_split = split_datasets(pairs)
    evaluation_loaders = {
        split_name: evaluation_loader(
            datasets_by_split[split_name], configuration.batch_size
        )
        for split_name in ("validation", "test")
    }
    validation_dataset = datasets_by_split["validation"]
    early_stopping_indices = sorted(
        np.random.default_rng(configuration.seed)
        .choice(
            len(validation_dataset),
            size=min(configuration.early_stopping_pair_count, len(validation_dataset)),
            replace=False,
        )
        .tolist()
    )
    early_stopping_loader = evaluation_loader(
        validation_dataset, configuration.batch_size, early_stopping_indices
    )
    # Every rank seeds alike, so the fresh head and adapters start identical
    model = placement.prepare_for_training(build_model(configuration, placement))
    train_until_no_improvement(
        model,
        datasets_by_split["train"],
        early_stopping_loader,
        configuration.batch_size,
        configuration.learning_rate,
        configuration.warmup_steps,
        steps_per_round=configuration.evaluation_interval_steps,
        patience=configuration.patience,
        seed=configuration.seed,
        log_metrics=log_metrics,
        placement=placement,
        micro_batch_size=configuration.micro_batch_size,
        state_path=state_path,
        checkpoint_interval_steps=configuration.checkpoint_interval_steps,
        after_save=after_save,
        max_steps=None
        if configuration.max_epochs is None
        else configuration.max_epochs
        * full_batches_per_epoch(datasets_by_split["train"], configuration.batch_size),
    )
    split_metrics = []
    for split_name, split_loader in evaluation_loaders.items():
        metrics = evaluate(model, split_loader, placement.device)
        log_metrics(logged_metrics(f"final_{split_name}", metrics))
        split_metrics.append({"split": split_name} | metrics | asdict(configuration))
    best_state, _ = placement.full_state(model)
    return model, best_state, pd.DataFrame(split_metrics)


def build_model(
    configuration: RewardModelConfiguration, placement: Placement
) -> RewardModel:
    """A fresh reward model, its layers already on the GPUs if model parallel."""
    return REWARD_MODEL_CLASSES[configuration.model_type](
        configuration.encoder_name,
        configuration.max_tokens,
        configuration.lora_rank,
        configuration.gradient_checkpointing,
        device_map=placement.device_map,
    )


def training_placement(configuration: RewardModelConfiguration) -> Placement:
    """Where this process trains ``configuration``."""
    return placement_for(configuration.sharding, training=True)


def inference_placement(configuration: RewardModelConfiguration) -> Placement:
    """Where ``configuration``'s checkpoint scores, always in one process."""
    return placement_for(configuration.sharding, training=False)


def state_directory(configuration: RewardModelConfiguration, prefix: str) -> Path:
    """Local resumable state, under ``$BLACKWELL_ITA_STATE_DIR``."""
    root = os.environ.get(STATE_DIRECTORY_VARIABLE) or (
        Path.home() / ".cache" / "blackwell-ita" / "training-state"
    )
    return Path(root) / prefix / configuration.name


def pushes_training_state(configuration: RewardModelConfiguration) -> bool:
    """Whether resumable state also goes to the hub after every save.

    Only a LoRA run's state is small enough, and only when writing straight
    to the hub. A full fine-tune's is 16 bytes a parameter (64 GB at 4B) and
    stays on local disk.
    """
    return configuration.lora_rank is not None and local_hub() is None


def wandb_run_id(directory: Path) -> str:
    """The run's wandb id, made on first start, so a resumed job logs to the same run."""
    id_path = directory / "wandb_run_id"
    if not id_path.exists():
        id_path.write_text(uuid.uuid4().hex[:12])
    return id_path.read_text().strip()


def ensure_trained(
    configuration: RewardModelConfiguration, pairs: pd.DataFrame, prefix: str
) -> pd.DataFrame:
    """Train and upload the checkpoint and metrics unless the hub has them.

    Resumable state lives in ``state_directory`` until the checkpoint is
    uploaded; a rerun, such as a requeued Slurm job, resumes from it. Only
    rank 0 logs and uploads. Returns the validation and test metrics.
    """
    if hub_file_exists(
        REWARD_MODELS_REPOSITORY, configuration.checkpoint_filename, prefix
    ):
        return read_hub_dataframe(
            REWARD_MODELS_REPOSITORY, configuration.metrics_filename, prefix
        )
    placement = training_placement(configuration)
    directory = state_directory(configuration, prefix)
    state_path = directory / configuration.training_state_filename
    log_metrics: Callable[[dict], None] = lambda row: None
    wandb_run = None
    if placement.is_main:
        directory.mkdir(parents=True, exist_ok=True)
        if (
            pushes_training_state(configuration)
            and not state_path.exists()
            and hub_file_exists(
                REWARD_MODELS_REPOSITORY, configuration.training_state_filename, prefix
            )
        ):
            shutil.copyfile(
                download_hub_file(
                    REWARD_MODELS_REPOSITORY,
                    configuration.training_state_filename,
                    prefix,
                ),
                state_path,
            )
        wandb_run = wandb.init(
            project=WANDB_PROJECT,
            name=f"{prefix}_{configuration.name}",
            config=asdict(configuration) | {"hub_prefix": prefix},
            id=wandb_run_id(directory),
            resume="allow",
        )
        wandb_run.define_metric("*", step_metric="step")
        log_metrics = wandb_run.log
    placement.barrier()
    trained_model, best_state, trained_metrics = train_reward_model(
        configuration,
        pairs,
        placement,
        log_metrics,
        state_path=state_path,
        after_save=(
            lambda path: upload_hub_file(REWARD_MODELS_REPOSITORY, path, prefix)
        )
        if pushes_training_state(configuration)
        else None,
    )
    if wandb_run is not None:
        wandb_run.finish()
        upload_dataframe(
            REWARD_MODELS_REPOSITORY,
            configuration.metrics_filename,
            trained_metrics,
            prefix,
        )
        local_checkpoint_path = directory / configuration.checkpoint_filename
        save_reward_model(
            trained_model,
            local_checkpoint_path,
            {
                name.removeprefix("scorer."): tensor
                for name, tensor in best_state.items()
            },
        )
        upload_hub_file(REWARD_MODELS_REPOSITORY, local_checkpoint_path, prefix)
        # The checkpoint is safe, so the resumable state is no longer needed
        shutil.rmtree(directory)
    placement.barrier()
    return trained_metrics


def load_trained(
    configuration: RewardModelConfiguration, prefix: str, placement: Placement
) -> RewardModel:
    """Load a trained checkpoint from the hub for scoring."""
    return load_reward_model(
        download_hub_file(
            REWARD_MODELS_REPOSITORY, configuration.checkpoint_filename, prefix
        ),
        placement,
    )
