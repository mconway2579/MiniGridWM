#!/usr/bin/env bash
set -e

LOGDIR="${TB_LOGDIR:-runs}"
mkdir -p "$LOGDIR"

# Background the TensorBoard server; --net=host in docker_run.sh exposes :6006
# on host loopback so the host browser hits localhost:6006 directly.
tensorboard --logdir "$LOGDIR" --host 0.0.0.0 --port 6006 \
    --reload_interval 5 --reload_multifile true \
    >/tmp/tensorboard.log 2>&1 &
echo "tensorboard started on :6006 (logs at /tmp/tensorboard.log)"

exec "$@"
