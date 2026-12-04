#!/bin/bash
# Login node only, as jobs have no internet. Uploads what the jobs wrote to
# the local hub, refreshes the cache with every run's model weights and hub
# files, removes the uploaded files from the local hub, and syncs the
# offline wandb runs. Run it once before the first jobs, after jobs finish,
# and after anything changes on the hub from elsewhere. Safe to repeat;
# unchanged files and synced runs are skipped.
#     bash slurm/sync.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

blackwell-ita sync
shopt -s nullglob
offline_runs=("$WANDB_DIR"/wandb/offline-run-*)
if [ ${#offline_runs[@]} -gt 0 ]; then
    wandb sync "${offline_runs[@]}"
fi
du -sh "$HF_HOME"
