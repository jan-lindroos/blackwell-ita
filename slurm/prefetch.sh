#!/bin/bash
# Login node only, and downloads only: caches the weights of every model the
# runs train and the hub files their stages read, as the jobs run offline.
#     bash slurm/prefetch.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

blackwell-ita prefetch
du -sh "$HF_HOME"
