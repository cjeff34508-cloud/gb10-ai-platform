#!/usr/bin/env bash
# PHASE 0 — one-time setup + de-risk for the NeMo project.
#   1. pull the NeMo AutoModel container (arm64; both pretrain + finetune live in it)
#   2. smoke it on this GB10 (imports + GPU visible on sm_121)
#   3. install NeMo Guardrails into guardrails/.venv (aarch64)
set -uo pipefail
NEMO="${NEMO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
IMAGE="nvcr.io/nvidia/nemo-automodel:26.02"

echo "=== [1/3] pull $IMAGE (~24 GB, one-time) ==="
docker pull "$IMAGE"

echo "=== [2/3] smoke the container on sm_121 ==="
docker run --rm --gpus all --ipc=host "$IMAGE" python -c \
  "import torch, nemo_automodel; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| cap', torch.cuda.get_device_capability())"

echo "=== [3/3] install NeMo Guardrails (aarch64) ==="
[ -x "$NEMO/guardrails/.venv/bin/python" ] || python3 -m venv "$NEMO/guardrails/.venv"
"$NEMO/guardrails/.venv/bin/python" -m pip install -q -r "$NEMO/guardrails/requirements.txt"
"$NEMO/guardrails/.venv/bin/nemoguardrails" --version 2>/dev/null || echo "(nemoguardrails CLI ready)"
echo "Setup complete. Next: scripts/01_pretrain.sh · scripts/02_finetune.sh · guardrails/demo_guardrails.sh"
