#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Stage the HF token into the build context so the Dockerfile can COPY it.
# Token ends up baked into one image layer — acceptable only because this
# image stays local. Cleaned up on exit even if build fails.
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
if [[ ! -f "$HF_TOKEN_FILE" ]]; then
    echo "missing $HF_TOKEN_FILE -- run 'hf auth login' on the host first" >&2
    exit 1
fi
cp "$HF_TOKEN_FILE" .hf_token
trap 'rm -f .hf_token' EXIT

docker build -t minigridwm:latest .
