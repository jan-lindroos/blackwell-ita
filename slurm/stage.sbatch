#!/bin/bash
# Runs one blackwell-ita stage, or a smoke test. submit.sh sets the
# partition, GPUs, CPUs, time and NPROC (processes) from `blackwell-ita jobs`;
# by hand:
#     sbatch --account="$SULIS_ACCOUNT" --partition=gpu --gres=gpu:ampere_a100:1 \
#         --cpus-per-task=42 --time=24:00:00 --export=ALL,NPROC=1 \
#         slurm/stage.sbatch score-proxy --run qwen --proxy llama3_1b_pairwise
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=3850
# Requeued after preemption or a node failure, and by the trap below
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
set -euo pipefail
# submit.sh starts jobs in the repository root (--chdir)
source slurm/env.sh
job_environment

# Ten minutes before the time limit, requeue: the stage resumes from its
# last saved training state, or its last uploaded scores
trap 'echo "time limit near: requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"' USR1

echo "== $(date) $SLURM_JOB_NAME on $(hostname), restart ${SLURM_RESTART_COUNT:-0}: $*"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>/dev/null || true
# In the background, so the shell can take the signal while it runs
srun $(launcher) "$@" &
wait $!
