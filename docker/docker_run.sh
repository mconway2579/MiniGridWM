#!/usr/bin/env bash
set -euo pipefail

XAUTH_HOST="${XAUTHORITY:-$HOME/.Xauthority}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Grant the local container access to the X server (revoked on exit).
xhost +local:docker > /dev/null
trap 'xhost -local:docker > /dev/null' EXIT

docker run --rm -it \
    --gpus all \
    --net=host \
    -e DISPLAY="${DISPLAY:-:0}" \
    -e XAUTHORITY="$XAUTH_HOST" \
    -e QT_X11_NO_MITSHM=1 \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e MINARI_DATASETS_PATH=/workspace/MiniGridWM/dataset \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$XAUTH_HOST:$XAUTH_HOST:ro" \
    -v "$HOME/.cache/huggingface/token:/root/.cache/huggingface/token:ro" \
    -v "$REPO_DIR:/workspace/MiniGridWM" \
    -w /workspace/MiniGridWM \
    minigridwm:latest "$@"
