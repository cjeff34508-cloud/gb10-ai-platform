# gb10-nemo — Build · Fine-tune · Guard with NVIDIA NeMo (CLI)

Project 5 on the GB10: a CLI-first walkthrough of the full **NVIDIA NeMo** model lifecycle —
**pretrain from scratch**, **LoRA fine-tune**, and **NeMo Guardrails** — all real NeMo, verified on
this aarch64/Blackwell (sm_121) box.

**CLAUDE.md is authoritative.** Talk-track: `docs/DEMO.md`. Quick start:

```bash
bash scripts/00_setup.sh            # one-time: pull NeMo container + install NeMo Guardrails
~/proj-switch.sh down               # free the GPU for training
bash scripts/01_pretrain.sh         # BUILD: nanoGPT from scratch (loss 10.85 -> 3.82)
bash scripts/02_finetune.sh         # FINE-TUNE: OLMo-2-1B LoRA on SQuAD (loss 4.13 -> 0.09)
docker start qwen-vllm              # bring a model up on :8503
bash guardrails/demo_guardrails.sh  # GUARDRAILS: topical + input/output self-check
```

Container: `nvcr.io/nvidia/nemo-automodel:26.02` (both training pillars) · `nemoguardrails 0.23.0`
(pip). One heavy GPU workload at a time — training and serving never overlap.
