#!/bin/bash
# Queues a run's stages, each after the jobs it needs (--dependency=afterok),
# or one smoke job per model. On a login node, from the repository root:
#     bash slurm/submit.sh smoke
#     bash slurm/submit.sh qwen      # or gemma
# Each line of `blackwell-ita jobs` is one job: its name, the jobs it waits
# for, its kind, GPUs, processes, time limit and command.
set -euo pipefail
source "$(dirname "$0")/env.sh"

target="${1:?usage: slurm/submit.sh smoke|gemma|qwen}"
: "${SULIS_ACCOUNT:?set SULIS_ACCOUNT, e.g. in ~/.bashrc}"
if [ "$target" = smoke ]; then listing=(--smoke); else listing=(--run "$target"); fi

declare -A job_ids
while read -r name after kind gpus processes time rest; do
    read -r -a arguments <<<"$rest"
    flags=(
        --account="$SULIS_ACCOUNT" --job-name="$target-$name" --time="$time"
        --chdir="$REPO" --output="$WORK/logs/%x-%j.out"
        --nodes=1 --ntasks-per-node=1 --mem-per-cpu="$MEM_PER_CPU"
        --export=ALL,NPROC="$processes"
    )
    script=slurm/stage.sbatch
    case "$kind" in
        gpu) flags+=(--partition="$GPU_PARTITION") ;;
        smoke) flags+=(--partition="$DEVEL_PARTITION"); script=slurm/smoke.sbatch ;;
        cpu) flags+=(--partition="$CPU_PARTITION" --cpus-per-task=16) ;;
    esac
    if [ "$gpus" -gt 0 ]; then
        flags+=(--gres="gpu:$GPU_TYPE:$gpus" --cpus-per-task=$((CPUS_PER_GPU * gpus)))
    fi
    if [ "$after" != - ]; then
        dependency=afterok
        for needed in ${after//,/ }; do dependency+=":${job_ids[$needed]}"; done
        flags+=(--dependency="$dependency")
    fi
    job_id=$(sbatch --parsable "${flags[@]}" "$REPO/$script" "${arguments[@]}")
    job_ids[$name]=${job_id%%;*}
    echo "$name: job ${job_ids[$name]} (${gpus} GPUs, $time) ${arguments[*]}"
done < <(blackwell-ita jobs "${listing[@]}")
echo "Logs in $WORK/logs. Watch with: squeue --me"
