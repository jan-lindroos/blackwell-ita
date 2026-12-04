#!/bin/bash
# On gpu-devel (1 hour, up to 3 GPUs): checks the driver and CUDA, then runs
# `blackwell-ita smoke` for one model: a few full-length training steps, a
# save and reload of the training state, and a full-length scoring batch.
# Appends peak memory per GPU and timings to $WORK/smoke.tsv. Queue one per
# model with `slurm/submit.sh smoke`.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=3850
set -euo pipefail
# submit.sh starts jobs in the repository root (--chdir)
source slurm/env.sh
job_environment

echo "== $(date) $SLURM_JOB_NAME on $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
# torch is the CUDA 12.6 build; a driver too old for it fails here, clearly
srun python - <<'PYTHON'
import torch

print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
print(f"cuda available: {torch.cuda.is_available()}, {torch.cuda.device_count()} GPUs")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable: compare the driver above with CUDA 12.6")
PYTHON

# The arguments start with the command, smoke
srun $(launcher) "$@" --output "$WORK/smoke.tsv"
column -t -s $'\t' "$WORK/smoke.tsv"
