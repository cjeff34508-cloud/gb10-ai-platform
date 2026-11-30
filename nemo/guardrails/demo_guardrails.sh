#!/usr/bin/env bash
# PILLAR 3 — GUARDRAILS: run the NeMo Guardrails battery against the local vLLM (:8503).
# Requires a served model on :8503 (bring the 30B up: ~/proj-switch.sh hermes, or docker start qwen-vllm).
# The rails are model-agnostic; config.yml points the main model at :8503.
set -uo pipefail
NEMO="${NEMO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-vllm}"          # vLLM ignores the value
export OPENAI_API_BASE="${OPENAI_API_BASE:-http://localhost:8503/v1}"

curl -s -m3 http://localhost:8503/v1/models | grep -q '"id"' \
  || { echo "No model on :8503 — start one first (~/proj-switch.sh hermes)"; exit 1; }

echo "=== scripted battery (on-topic / off-topic / unsafe / jailbreak) ==="
"$NEMO/guardrails/.venv/bin/python" "$NEMO/guardrails/test_battery.py" "$NEMO/guardrails/config"

echo
echo "Interactive:  OPENAI_API_KEY=local-vllm \\"
echo "  $NEMO/guardrails/.venv/bin/nemoguardrails chat --config=$NEMO/guardrails/config"
echo "Server (OpenAI-compatible REST):  ... nemoguardrails server --config=$NEMO/guardrails/config"
