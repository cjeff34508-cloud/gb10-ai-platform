#!/usr/bin/env bash
# Start the Nemotron 3.5 Lightning (NVFP4) vLLM server on :8000.
#
# This is the manual/foreground path. The supported way to run it is the systemd
# user unit `nemotron-vllm.service`, which uses these same flags and restarts on
# boot. Use this script for one-off experiments with the flags.
set -euo pipefail

ROOT="${ROOT:-$HOME/gb10-nemotron}"
CONTAINER=nemotron-vllm
IMAGE=vllm/vllm-openai:v0.27.1
MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
DRAFT=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark

# shellcheck disable=SC1090
set -a; . "$ROOT/etc/vllm.env"; set +a
: "${VLLM_API_KEY:?VLLM_API_KEY missing from $ROOT/etc/vllm.env}"

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

bash "$HOME/gb10-switch/one-model-guard.sh" nemotron || exit 1   # box rule: one model at a time
exec docker run --rm --name "$CONTAINER" \
  --network gb10nem-net \
  --gpus all --ipc=host \
  -p 8000:8000 \
  -v "$ROOT/models/hf:/models/hf" \
  -e HF_HOME=/models/hf \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e VLLM_NO_USAGE_STATS=1 \
  -e DO_NOT_TRACK=1 \
  "$IMAGE" \
  --model "$MODEL" \
  --served-model-name nemotron-3.5-lightning \
  --moe-backend marlin \
  --kv-cache-dtype fp8 \
  --max-model-len 524288 \
  --max-num-seqs 8 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.85 \
  --kv-cache-memory=25769803776 \
  --speculative_config.model "$DRAFT" \
  --speculative_config.num_speculative_tokens 3 \
  --mamba-backend flashinfer \
  --mamba-cache-mode align \
  --reasoning-parser nemotron_v3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --api-key "$VLLM_API_KEY" \
  --host 0.0.0.0 --port 8000
