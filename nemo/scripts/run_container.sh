#!/usr/bin/env bash
# Exec into the NeMo AutoModel container with the project + HF cache mounted.
# Training is a HEAVY GPU workload — mem-guarded, and you must stop any other vLLM first
# (one heavy GPU workload at a time on this unified-memory box).
#   run_container.sh                 # interactive shell inside the container
#   run_container.sh <cmd...>        # run a command in the container and exit
set -uo pipefail
IMAGE="nvcr.io/nvidia/nemo-automodel:26.02"
PROJ="${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

bash "$PROJ/../bin/mem_guard.sh" || { echo "mem-guard refused (free the GPU first)"; exit 1; }

exec docker run --rm -it \
  --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$PROJ:/workspace/proj" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e HF_TOKEN="$(cat "$HOME/.cache/huggingface/token" 2>/dev/null || true)" \
  -w /workspace \
  "$IMAGE" "$@"
