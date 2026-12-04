# Sourced by every script in slurm/. Nothing here is specific to one user,
# except SULIS_ACCOUNT, which you set once, e.g. in ~/.bashrc:
#     export SULIS_ACCOUNT=suxxx-yourproject
# Every path lives under $BLACKWELL_ITA_WORK, in your home by default (GPFS,
# 2 TB, no backup): the hub's results only stay local until `push.sh`.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${BLACKWELL_ITA_WORK:-$HOME/blackwell-ita-work}"

# Model weights and hub files, filled by prefetch.sh and read offline by jobs
export HF_HOME="$WORK/huggingface"
# What jobs would upload, until push.sh uploads it from the login node
export BLACKWELL_ITA_LOCAL_HUB="$WORK/local-hub"
# Resumable training state; deleted once a model's checkpoint is written
export BLACKWELL_ITA_STATE_DIR="$WORK/training-state"
# wandb writes its offline runs to $WANDB_DIR/wandb
export WANDB_DIR="$WORK"
# The locked environment uv made, and uv itself
export PATH="$REPO/.venv/bin:$HOME/.local/bin:$PATH"

# Sulis partitions and GPUs. A job cannot mix GPU types; the A100s have 40 GB
GPU_PARTITION="${GPU_PARTITION:-gpu}"
DEVEL_PARTITION="${DEVEL_PARTITION:-gpu-devel}"
CPU_PARTITION="${CPU_PARTITION:-compute}"
GPU_TYPE="${GPU_TYPE:-ampere_a100}"
# Sulis recommends about 42 of a GPU node's 128 cores per GPU, 3850 MB each
CPUS_PER_GPU=42
MEM_PER_CPU=3850

mkdir -p "$HF_HOME" "$BLACKWELL_ITA_LOCAL_HUB" "$BLACKWELL_ITA_STATE_DIR" "$WORK/logs"

# Inside a job: no internet is assumed, so nothing may reach the hub or wandb
job_environment() {
    export HF_HUB_OFFLINE=1
    export WANDB_MODE=offline
    export TOKENIZERS_PARALLELISM=false
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    # Since Slurm 22.05 srun no longer passes on the job's --cpus-per-task
    if [ -n "${SLURM_CPUS_PER_TASK:-}" ]; then
        export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
    fi
}

# One process, or under torchrun one per GPU on this node
launcher() {
    if [ "${NPROC:-1}" -gt 1 ]; then
        echo torchrun --standalone --nproc-per-node="$NPROC" --no-python blackwell-ita
    else
        echo blackwell-ita
    fi
}
