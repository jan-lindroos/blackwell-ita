#!/bin/bash
# Login node, after jobs finish, or any time to share progress: uploads what
# the offline jobs wrote to the hub, refreshes the cache from the hub and
# removes the uploaded files from the local hub, then syncs the wandb runs.
# Safe to repeat; unchanged files and synced runs are skipped.
#     bash slurm/push.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

blackwell-ita push
shopt -s nullglob
offline_runs=("$WANDB_DIR"/wandb/offline-run-*)
if [ ${#offline_runs[@]} -gt 0 ]; then
    wandb sync "${offline_runs[@]}"
fi
