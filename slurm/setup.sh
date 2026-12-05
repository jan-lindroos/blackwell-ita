#!/bin/bash
# One-time setup, on a Sulis login node, from the repository root:
#     bash slurm/setup.sh
# Installs uv without root, builds the locked environment (torch from the
# CUDA 12.6 wheel index), and logs in to Hugging Face and wandb.
set -euo pipefail
source "$(dirname "$0")/env.sh"

: "${SULIS_ACCOUNT:?set SULIS_ACCOUNT first, e.g. in ~/.bashrc}"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen --project "$REPO"

# The token lands in $HF_HOME, which every script here points at. It needs
# write access to the blackwell-ita organisation and Meta's Llama licence
hf auth whoami >/dev/null 2>&1 || hf auth login
# wandb is only used to sync offline runs, from the login node
wandb login

echo "Set up. Work directory: $WORK"
