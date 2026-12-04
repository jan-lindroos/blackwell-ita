#!/bin/bash
# Login node only, and downloads only: caches the weights of every model a
# run trains and the hub files its stages read, as the jobs run offline.
#     bash slurm/prefetch.sh gemma qwen
set -euo pipefail
source "$(dirname "$0")/env.sh"

for run in "${@:?usage: slurm/prefetch.sh gemma|qwen ...}"; do
    blackwell-ita prefetch --run "$run"
done
du -sh "$HF_HOME"
