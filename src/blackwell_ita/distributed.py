"""Where a model runs. This is the one module that knows about ranks, devices
and sharding: everything else asks a ``Placement``.

A configuration names a training ``sharding``:

- ``none``: one process on one GPU, or the CPU.
- ``fsdp``: one process per GPU under torchrun, the model sharded with
  FSDP2's ``fully_shard``, so its fp32 weights, gradients and AdamW moments
  are split across the GPUs. Each decoder layer is gathered in bf16 only
  while it computes.
- ``model_parallel``: one process, the bf16 model's layers split across every
  visible GPU by ``device_map`` and run one GPU after another. Slower than
  sharding, but nothing is gathered or communicated, which suits a large
  frozen model with small LoRA adapters.

Inference always runs in one process: an ``fsdp`` model scores on one GPU in
bf16, a ``model_parallel`` one keeps its layer split.
"""

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as torch_distributed
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.tensor import DTensor

SHARDINGS = ("none", "fsdp", "model_parallel")
# Rank 0 alone saves and loads the whole training state, ~64 GB for a 4B
# model, while the other ranks wait in a collective; the default is 10 minutes
COLLECTIVE_TIMEOUT = timedelta(hours=2)


def choose_strategy(
    sharding: str, world_size: int, cuda_device_count: int, training: bool
) -> str:
    """``cpu``, ``single_gpu``, ``fsdp`` or ``model_parallel``.

    Several processes are only for training an ``fsdp`` configuration. One
    process falls back to the simplest strategy the hardware allows, so the
    same configuration runs on a laptop CPU, one large GPU or a Sulis node.
    """
    if sharding not in SHARDINGS:
        raise ValueError(f"unknown sharding {sharding!r}, expected one of {SHARDINGS}")
    if world_size > 1:
        if not (training and sharding == "fsdp"):
            raise ValueError(
                f"{world_size} processes need fsdp training, but this is"
                f" {'training' if training else 'inference'} with sharding"
                f" {sharding!r}: launch it as one process"
            )
        return "fsdp"
    if cuda_device_count == 0:
        return "cpu"
    if sharding == "model_parallel" and cuda_device_count > 1:
        return "model_parallel"
    return "single_gpu"


def full_state_options(
    full_state_dict: bool = True,
    cpu_offload: bool = True,
    strict: bool = True,
    broadcast_from_rank0: bool = False,
) -> StateDictOptions:
    """By default whole, unsharded trainable tensors on rank 0's CPU only."""
    return StateDictOptions(
        full_state_dict=full_state_dict,
        cpu_offload=cpu_offload,
        ignore_frozen_params=True,
        strict=strict,
        broadcast_from_rank0=broadcast_from_rank0,
    )


@dataclass(frozen=True)
class Placement:
    """This process's strategy, rank and device."""

    strategy: str
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def is_main(self) -> bool:
        """Only the main process prints, logs to wandb and writes to the hub."""
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.strategy == "fsdp"

    @property
    def device(self) -> str:
        """Where inputs go. A model-parallel model's first layers are on GPU 0."""
        if self.strategy == "cpu" or not torch.cuda.is_available():
            return "cpu"
        return f"cuda:{self.local_rank}"

    @property
    def device_map(self) -> str | None:
        """The ``from_pretrained`` device map, splitting layers evenly by size."""
        return "balanced" if self.strategy == "model_parallel" else None

    @property
    def cuda_devices(self) -> list[int]:
        """The GPUs this process computes on."""
        if self.device == "cpu":
            return []
        if self.strategy == "model_parallel":
            return list(range(torch.cuda.device_count()))
        return [self.local_rank]

    def random_state(self) -> dict:
        """This process's CPU and GPU random number generator states."""
        return {
            "cpu": torch.get_rng_state(),
            "cuda": [torch.cuda.get_rng_state(device) for device in self.cuda_devices],
        }

    def set_random_state(self, state: dict) -> None:
        """Restore what ``random_state`` returned, so dropout resumes exactly."""
        torch.set_rng_state(state["cpu"])
        for device, device_state in zip(self.cuda_devices, state["cuda"], strict=True):
            torch.cuda.set_rng_state(device_state, device)

    def prepare_for_training[Model: torch.nn.Module](self, model: Model) -> Model:
        """Shard or move ``model``. A model-parallel model is already placed."""
        if self.strategy == "fsdp":
            shard(model, self.device)
        elif self.strategy != "model_parallel":
            model.to(self.device)
        return model

    def prepare_for_inference[Model: torch.nn.Module](self, model: Model) -> Model:
        """Move ``model`` for scoring, in bf16 on a single GPU.

        Checkpoints hold bf16 weights and scoring runs under bf16 autocast,
        so bf16 weights change nothing but halve the memory.
        """
        if self.strategy == "single_gpu":
            model.to(self.device, torch.bfloat16)
        elif self.strategy == "cpu":
            model.to("cpu")
        model.eval()
        return model

    def full_state(
        self, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None
    ) -> tuple[dict, dict]:
        """The trainable weights and optimizer state, unsharded, on rank 0's CPU.

        Keyed by parameter name, so they load at any world size. Other ranks
        get empty dicts. Collective: every rank must call it.
        """
        model_state = get_model_state_dict(model, options=full_state_options())
        if self.device == "cpu":
            # The CPU "offload" of a CPU tensor is the live parameter itself
            model_state = {
                name: tensor.clone() if isinstance(tensor, torch.Tensor) else tensor
                for name, tensor in model_state.items()
            }
        optimizer_state = (
            {}
            if optimizer is None
            else get_optimizer_state_dict(
                model, optimizer, options=full_state_options()
            )
        )
        return model_state, optimizer_state  # pyright: ignore[reportReturnType]

    def load_full_state(
        self,
        model: torch.nn.Module,
        model_state: dict,
        optimizer: torch.optim.Optimizer | None = None,
        optimizer_state: dict | None = None,
    ) -> None:
        """Load what ``full_state`` returned. Only rank 0 needs the tensors.

        Frozen weights are absent from the state, hence not strict. In one
        process the state is loaded as a plain state dict, which also suits a
        model-parallel model whose parameters sit on several GPUs.
        """
        options = full_state_options(
            full_state_dict=self.is_distributed,
            cpu_offload=False,
            strict=False,
            broadcast_from_rank0=self.is_distributed,
        )
        set_model_state_dict(model, model_state, options=options)
        if optimizer is not None:
            set_optimizer_state_dict(
                model, optimizer, optimizer_state or {}, options=options
            )

    def broadcast[Value](self, value: Value) -> Value:
        """Rank 0's ``value`` on every rank."""
        if not self.is_distributed:
            return value
        values = [value]
        torch_distributed.broadcast_object_list(values, src=0)
        return values[0]

    def gather[Value](self, value: Value) -> list[Value]:
        """Every rank's ``value``, in rank order, on every rank."""
        if not self.is_distributed:
            return [value]
        values = [None] * self.world_size
        torch_distributed.all_gather_object(values, value)
        return values  # pyright: ignore[reportReturnType]

    def mean(self, value: torch.Tensor) -> float:
        """The mean of a scalar over the ranks."""
        value = value.detach().float().to(self.device, copy=True)
        if self.is_distributed:
            torch_distributed.all_reduce(value, op=torch_distributed.ReduceOp.AVG)
        return value.item()

    def barrier(self) -> None:
        if self.is_distributed:
            torch_distributed.barrier()


def shard(model: torch.nn.Module, device: str) -> None:
    """FSDP2: shard every decoder layer, then the scorer as the root.

    The scorer's ``forward`` is what every loss and score goes through, and
    FSDP only gathers parameters in hooks on ``forward``. Weights stay fp32
    for AdamW and are gathered in bf16 on the GPU; gradients are reduced in
    fp32.
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    on_gpu = device.startswith("cuda")
    mesh = init_device_mesh("cuda" if on_gpu else "cpu", (world_size(),))
    mixed_precision = (
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if on_gpu
        else MixedPrecisionPolicy()
    )
    scorer: torch.nn.Module = getattr(model, "scorer", model)
    layers = [
        layer
        for name, module in scorer.named_modules()
        if name.endswith("layers") and isinstance(module, torch.nn.ModuleList)
        for layer in module
    ]
    if not layers:
        raise ValueError("found no decoder layers to shard")
    for layer in layers:
        fully_shard(layer, mesh=mesh, mp_policy=mixed_precision)
    fully_shard(scorer, mesh=mesh, mp_policy=mixed_precision)


def gradient_norm(parameters: list[torch.Tensor]) -> float:
    """The global L2 norm of the gradients, without clipping."""
    norm = torch.nn.utils.clip_grad_norm_(parameters, float("inf"))
    if isinstance(norm, DTensor):
        norm = norm.full_tensor()
    return norm.item()


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main_process() -> bool:
    """Whether this is rank 0, before or without a process group."""
    return int(os.environ.get("RANK", "0")) == 0


def placement_for(sharding: str, training: bool) -> Placement:
    """The placement for this process, joining the process group under torchrun."""
    strategy = choose_strategy(
        sharding, world_size(), torch.cuda.device_count(), training
    )
    if strategy != "fsdp":
        return Placement(strategy)
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not torch_distributed.is_initialized():
        torch_distributed.init_process_group(
            "nccl" if torch.cuda.is_available() else "gloo",
            timeout=COLLECTIVE_TIMEOUT,
        )
    return Placement(strategy, rank, world_size(), local_rank)


def shutdown() -> None:
    """Leave the process group, if this process joined one."""
    if torch_distributed.is_initialized():
        torch_distributed.destroy_process_group()
