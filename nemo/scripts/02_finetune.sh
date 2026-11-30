#!/usr/bin/env bash
# PILLAR 2 — FINE-TUNE: NeMo AutoModel LoRA on OLMo-2-1B (ungated) over SQuAD.
# HEAVY GPU job: free the GPU first (stop the 30B/personas). First run downloads OLMo (~2.5GB) + SQuAD.
set -uo pipefail
PROJ="${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
IMAGE="nvcr.io/nvidia/nemo-automodel:26.02"
mkdir -p "$PROJ/outputs"

echo "=== mem-guard (free the GPU first: proj-switch down) ==="
bash "$PROJ/../bin/mem_guard.sh" || { echo "REFUSED — free the GPU"; exit 1; }

echo "=== LoRA fine-tune OLMo-2-1B on SQuAD (container) ==="
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$PROJ:/workspace/proj" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e HF_TOKEN="$(cat "$HOME/.cache/huggingface/token" 2>/dev/null || true)" \
  -w /opt/Automodel "$IMAGE" bash -c '
    set -e
    rm -rf /workspace/proj/outputs/finetune_ckpt   # fresh run (no stale-resume)
    torchrun --nproc-per-node=1 examples/llm_finetune/finetune.py \
      -c /workspace/proj/configs/finetune_squad_peft.yaml
  ' 2>&1 | tee "$PROJ/outputs/finetune.log"

echo "=== loss trajectory ==="; grep -iE "step [0-9]+ .*loss" "$PROJ/outputs/finetune.log" | sed -n '1p;$p'
echo "=== saved LoRA adapter ==="; find "$PROJ/outputs/finetune_ckpt" -maxdepth 3 -name "*.safetensors" 2>/dev/null | tail -3
