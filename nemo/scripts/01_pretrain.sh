#!/usr/bin/env bash
# PILLAR 1 — BUILD: pretrain a nanoGPT FROM SCRATCH with NeMo AutoModel.
# Corpus = this box's own docs (self-contained, no external download). Tokenize -> .bin -> train.
# HEAVY GPU job: free the GPU first (stop the 30B/personas). mem-guarded.
set -uo pipefail
PROJ="${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
IMAGE="nvcr.io/nvidia/nemo-automodel:26.02"
mkdir -p "$PROJ/data/pretrain" "$PROJ/outputs"
# (checkpoints are written by root inside the container; we clear them IN-container below)

echo "=== [1/3] build corpus from the box's own docs (host) ==="
CORPUS="$PROJ/data/pretrain/corpus.txt"
: > "$CORPUS"
find "$HOME"/gb10-demo "$HOME"/gb10-agent-stack "$HOME"/gb10-agentic "$HOME"/qwen-hermes \
     "$HOME"/gb10-switch "$HOME"/gb10-nemo -type f \( -name "*.md" -o -name "*.py" -o -name "*.sh" \) \
     -not -path "*/.venv/*" -not -path "*/env/*" -not -path "*/__pycache__/*" -not -path "*/models/*" \
     -not -path "*/outputs/*" -not -path "*/pgdata/*" -not -path "*/logs/*" -not -path "*/backups/*" \
     -not -path "*/node_modules/*" -print0 2>/dev/null \
  | xargs -0 -I{} sh -c 'cat "{}"; echo' >> "$CORPUS" 2>/dev/null
cat "$HOME"/*.md >> "$CORPUS" 2>/dev/null || true
echo "corpus: $(wc -l < "$CORPUS") lines, $(du -h "$CORPUS" | cut -f1)"

echo "=== [2/3] mem-guard (free the GPU: stop the 30B/personas first) ==="
bash "$PROJ/../bin/mem_guard.sh" || { echo "REFUSED — free the GPU (proj-switch down)"; exit 1; }

echo "=== [3/3] tokenize + pretrain from scratch (container) ==="
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$PROJ:/workspace/proj" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e HF_TOKEN="$(cat "$HOME/.cache/huggingface/token" 2>/dev/null || true)" \
  -w /opt/Automodel "$IMAGE" bash -c '
    set -e
    rm -rf /workspace/proj/outputs/pretrain_ckpt   # always pretrain FRESH (no stale-resume)
    python /workspace/proj/scripts/prep_pretrain_data.py /workspace/proj/data/pretrain/corpus.txt /workspace/proj/data/pretrain
    echo "--- launching nanoGPT pretraining (random init) ---"
    torchrun --nproc-per-node=1 examples/llm_pretrain/pretrain.py -c /workspace/proj/configs/nanogpt_pretrain.yaml
  ' 2>&1 | tee "$PROJ/outputs/pretrain.log"

echo "=== done. loss trajectory: ==="
grep -iE "step|loss" "$PROJ/outputs/pretrain.log" | tail -15

echo "=== sample from the from-scratch model (rough by design — 30M params, 300 steps) ==="
docker run --rm -v "$PROJ:/workspace/proj" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -w /opt/Automodel "$IMAGE" python /workspace/proj/scripts/gen_sample.py 2>&1 | grep -vE "attention mask|warnings.warn|causal_conv1d" | tail -8
