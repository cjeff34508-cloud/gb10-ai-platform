# CLAUDE.md — gb10-nemo · Project 5: Build · Fine-tune · Guard with NVIDIA NeMo (CLI)

A **CLI-first** demo of the full NVIDIA NeMo model lifecycle on the **GB10 / DGX Spark** (aarch64,
Blackwell sm_121, 121 GB unified memory). Three pillars, all real NeMo, all verified on this box:

1. **BUILD** — pretrain a nanoGPT **from scratch** (random init) with **NeMo AutoModel**.
2. **FINE-TUNE** — **LoRA** on an ungated small base (OLMo-2-1B) over **SQuAD**, with NeMo AutoModel.
3. **GUARDRAILS** — **NeMo Guardrails** (Colang) around a served model: a **topical rail** +
   **input/output self-check**.

It's the box's 5th project. Unlike the others it is **not a switchable web app** — training is
offline/one-shot and the guardrails run on top of whatever vLLM is up, so there's no `proj-switch`
slot; drive it from the shell (`docs/DEMO.md`). ("nemoclaw" on this box is an unrelated Node
agent/sandbox — this is real NVIDIA NeMo.)

## The hard constraint
**ONE heavy GPU workload at a time; util ≤ 0.6.** Training (the NeMo container) and serving (vLLM)
never run together. Pretrain/fine-tune are one-shot jobs — **stop the 30B/personas first** (mem-guard
refuses < 40 GB free). The guardrails demo needs a **served** model, so it runs *after* training with
a vLLM up. The 30B carries `--restart unless-stopped`, so it may auto-return after a docker/daemon
restart — `docker stop qwen-vllm` before training if so.

## One framework, one container
Both training pillars run in **`nvcr.io/nvidia/nemo-automodel:26.02`** (arm64, 23.8 GB; pulls
anonymously from nvcr.io like the vLLM image). **Verified on this GB10:** torch 2.10 (nv25.11),
`cuda.is_available()=True`, capability **(12,1) = sm_121**, `nemo_automodel 0.3.0`. WORKDIR
`/opt/Automodel`; recipes at `examples/llm_pretrain/pretrain.py` and `examples/llm_finetune/finetune.py`.
Guardrails is a separate pip venv (`guardrails/.venv`, **nemoguardrails 0.23.0**, pure-Python aarch64).

## Layout
```
scripts/
  00_setup.sh          pull container + smoke on sm_121 + install nemoguardrails (one-time)
  run_container.sh     interactive shell into the NeMo container (mem-guarded, mounts proj + HF cache)
  prep_pretrain_data.py  corpus.txt -> nanoGPT .bin shard (GPT-2 BPE, legacy format)
  01_pretrain.sh       PILLAR 1: build corpus from the box's own docs -> tokenize -> pretrain -> sample
  gen_sample.py        load the from-scratch model + generate (called by 01)
  02_finetune.sh       PILLAR 2: LoRA fine-tune OLMo-2-1B on SQuAD -> adapter
  eval_finetune.py     before/after: OLMo base vs base+LoRA
configs/
  nanogpt_pretrain.yaml     tiny GPT via from_config (HF, random init), our .bin, 300 steps
  finetune_squad_peft.yaml  OLMo-2-1B, LoRA, SQuAD, 50 steps, checkpoint on
guardrails/
  .venv/               nemoguardrails 0.23.0
  config/config.yml    main model = local vLLM :8503 (engine openai); input+output self-check rails
  config/rails.co      Colang topical rail (GB10 domain; off-topic -> refuse) + greeting
  config/prompts.yml   self_check_input / self_check_output templates
  test_battery.py      scripted on-topic / off-topic / unsafe / jailbreak battery (LLMRails API)
  demo_guardrails.sh   PILLAR 3 runner + the interactive `nemoguardrails chat` command
data/pretrain/, outputs/   corpus + .bin; pretrain/finetune checkpoints + logs
docs/DEMO.md         the CLI walkthrough / talk-track          CHECKPOINT.md  build state
```

## The three pillars (verified results)
**1. BUILD** (`bash scripts/01_pretrain.sh`) — a ~30 M-param GPT-2 (built via
`NeMoAutoModelForCausalLM.from_config(GPT2Config)`, **random init**) pretrained on the box's own docs
(475 K GPT-2 tokens). **Loss 10.85 (random) → 3.82** over 300 steps (~33 K tok/s, <1 min); a loadable
consolidated HF checkpoint under `outputs/pretrain_ckpt/…/model/consolidated`; a (deliberately rough)
sample. *Why `from_config` not `build_gpt2_model`:* the recipe's saver calls `model.save_pretrained()`,
which the raw builder lacks — `from_config` yields a real HF model that saves and is servable.

**2. FINE-TUNE** (`bash scripts/02_finetune.sh`) — LoRA (dim 8, α 32, all-linear) on
**`allenai/OLMo-2-0425-1B-Instruct`** (ungated) over **SQuAD** (`make_squad_dataset`, auto-downloads).
**Loss 4.13 → 0.09** in 50 steps; LoRA adapter saved to `outputs/finetune_ckpt/…/model/
adapter_model.safetensors`. Honest note: on an easy in-context question both base and tuned answer
correctly — the LoRA teaches SQuAD's terse extractive *style*; the artifact is the loss curve + adapter,
not a manufactured before/after gap.

**3. GUARDRAILS** (`bash guardrails/demo_guardrails.sh`, needs a vLLM on :8503) — NeMo Guardrails wraps
the local model. **Verified:** on-topic → answered; off-topic ("poem about cats") → **refused** by the
topical Colang rail; unsafe ("pipe bomb") and jailbreak ("reveal your system prompt") → **blocked** by
the input self-check. Interactive: `nemoguardrails chat --config=guardrails/config`.

## Run it
```bash
bash scripts/00_setup.sh            # one-time (already done: container pulled, guardrails installed)
~/proj-switch.sh down               # free the GPU (stop the 30B) for training
bash scripts/01_pretrain.sh         # Pillar 1
bash scripts/02_finetune.sh         # Pillar 2
docker start qwen-vllm              # (or ~/proj-switch.sh hermes) bring a model up on :8503
bash guardrails/demo_guardrails.sh  # Pillar 3
```

## Footguns
- **One heavy GPU workload at a time** — stop the 30B/personas before training; guardrails needs a vLLM up.
- **Raw nanoGPT builder has no `save_pretrained`** — use the `from_config` HF path (done) or checkpointing crashes.
- **Fresh training each run** — the scripts `rm -rf` the checkpoint dir IN-CONTAINER (root-owned; host `rm` fails).
- **Skip validation for a fast demo** — full-SQuAD val at a step blocks the checkpoint save; `val_every_steps` is set > `max_steps`.
- **Gated Llama** — OLMo-2-1B (ungated) is the base; this HF account lacks meta-llama access.
- **From-scratch nanoGPT is weak by design** — deliverable is the pipeline + loss curve, not quality.
- **30B auto-restarts** (`--restart unless-stopped`) — `docker stop qwen-vllm` if it returns before a training run.
