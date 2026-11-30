# Field Findings — running production-style AI on a Dell Pro Max GB10

What actually happened running eight AI workloads on one desk-side GB10 (NVIDIA Grace Blackwell, sm_121,
aarch64, 128 GB unified memory) between June and November 2026. Each finding follows the same
shape: **symptom → root cause → what was changed → how it was verified.** None of these came from
documentation. Several contradict it.

These are the things that sink a proof-of-value in week two, and the reason this repo exists.

---

## Platform and memory

### 1. Over-committing unified memory hangs the whole machine instead of raising an OOM
- **Symptom:** at `--gpu-memory-utilization` 0.82–0.85, sustained decode froze the entire box. It needed a hard power reset (2026-06-30).
- **Cause:** on unified memory, GPU memory *is* system RAM. The allocator deadlocks the kernel under pressure instead of failing the allocation.
- **Changed:** a box-wide ceiling of ~0.6 util for long-running servers. Every model launch is now gated by a memory guard (`bin/mem_guard.sh`) and the one-model guard (#2).
  Benchmarks refuse to allocate rather than hope: they check live free memory first.
- **Lesson:** on unified-memory systems, capacity planning is a *safety* control, not a performance one.

### 2. "One model at a time" held by convention only, until it was enforced
- **Symptom:** a health timer, a hand-run serve script, or a container with `--restart unless-stopped` could each silently stack a second model on the GPU.
- **Changed:** `switcher/one-model-guard.sh` runs before every model launch: as systemd `ExecCondition=` in each model unit, and right before `docker run` in every serve script.
  It waits up to 60 s for a legitimate handoff, then refuses with exit 75. All model containers moved to `--restart no`.
- **Subtle part:** `RestartPreventExitStatus=` only covers the *main* process. A refusal in `ExecStartPre=` still loops through `Restart=`.
  `ExecCondition=` treats exit codes 1–254 as "skip", not "fail", which is the correct primitive.
- **Verified:** 629 GPU samples over 21 minutes of deliberate attempts to start a second model never showed more than one model. Legitimate restarts still pass.

### 3. `docker stop` didn't free the GPU
- **Symptom:** the model container stopped and memory looked free. A later launch then failed with only 62 GiB available.
- **Cause:** the stack was supervised by systemd user units, and a 5-minute health timer resurrected the container.
- **Changed:** documented stop order (timer first, then service). The switcher stops supervisors, not containers.
- **Lesson:** know which layer owns a process before deciding how to stop it.

### 4. After a reboot, every GPU container failed with CUDA error 999
- **Symptom:** `nvidia-smi` worked on the host and in the container, but CUDA init failed in every `--gpus all` container.
- **Cause:** a static CDI spec (`/etc/cdi/nvidia.yaml`), written by a sandbox tool's onboarding, went stale across reboots. The vendor's refresh unit was disabled.
- **Changed:** enabled `nvidia-cdi-refresh.service` + `.path`, removed the static spec, and ordered docker after the refresh. No manual step since.

### 5. A model load refused for lack of memory right after a large download
- **Cause:** `torch.cuda.mem_get_info()` reports MemFree, not MemAvailable. Page cache left by a download looks like used memory.
- **Changed:** `drop_model_page_cache.py` (`posix_fadvise(DONTNEED)` on weight files) runs after downloads.

## Serving

### 6. A reasoning model returned `content: null`, 4 times in 6, on long prompts
- **Symptom:** VS Code extensions, chat UIs and agent frameworks showed empty replies from Nemotron 3.5 Lightning at 101K–257K-token prompts.
- **Cause:** on long prompts the model skips the thinking block. With no delimiter, the reasoning parser files the whole answer under `reasoning`.
- **Changed:** [`gateway/`](gateway/), a thin OpenAI-compatible proxy that promotes reasoning into content when content is empty, in both JSON and SSE.
  It doesn't buffer, rewrite prompts, or hold state.
- **Verified:** 0 empty replies in 6 through the gateway. The CI tests cover both response paths and the never-overwrite case.

### 7. A published model size was wrong by 22 GiB
- **Symptom:** Poolside Laguna S-2.1 NVFP4 is "~71 GB" in every guide. The server couldn't start at util 0.8.
- **Cause:** read from the safetensors headers, the checkpoint is **92.9 GiB**. Only the MoE experts are FP4; attention and `lm_head` stay BF16 (~57% BF16, ~38% packed U8, ~5% FP8 scales).
- **Changed:** the budget was re-derived from the headers. 0.92 util is the floor that fits, not a tuning choice.
- **Open issue, stated plainly:** with a VS Code + Claude Code session running, only ~111.2 GiB of the needed 111.9 GiB is free, so Laguna
  doesn't start as configured today. The fix candidates are util 0.91 or a smaller `--kv-cache-memory`. See [`laguna/`](laguna/).

### 8. DeepGEMM asserts on Blackwell sm_121, four minutes into startup
- **Symptom:** vLLM 0.27.1 with block-FP8 MoE (Qwen3.6-35B-A3B-FP8) crashed with `Unknown SF transformation` after the full weight load.
- **Changed:** `--moe-backend triton` + `VLLM_USE_DEEP_GEMM=0`. This applies to any block-FP8 MoE on this platform.

### 9. A mismatched parser stack fails silently
- **Symptom:** a server that answers `/v1/models` can still return prose instead of `tool_calls`, or dump chain-of-thought into `content`.
- **Changed:** every model gets a probe (`laguna/probe.sh`): reasoning split, structured and parallel tool calls, tok/s, and memory.
  It checks *both* wire formats (OpenAI and Anthropic), because different clients take different paths through vLLM. `enable_thinking`
  is always set explicitly. vLLM accepts only Bearer auth (`x-api-key` is ignored).

### 10. Speculative decoding and multi-LoRA *do* combine
- **Probed:** vLLM 26.05 accepts `--enable-lora` together with `--speculative-config`, with no static guard.
- **Measured:** Qwen3-8B with a Qwen3-0.6B draft went 13.8 → 28.8 tok/s (2.09×) on the base model and 13.3 → 28.7 on a LoRA adapter, with **byte-identical** output.
  This folded two model servers into one and removed a model swap from a live demo.

### 11. MTP speculative decoding: one draft token, not two
- **Measured** on Qwen3.6-35B-A3B: n=1 gave +14% single-stream with 84% acceptance. With n=2, vLLM reuses the single MTP layer twice, and it was *slower* under concurrency.

### 12. LoRA can't move to an FP8 MoE
- vLLM raises `NotImplementedError: LoRA is not supported for MXFP8 MoE`. 8B-shaped adapters also don't fit a 128-expert model.
  This was written down because an earlier note claimed it worked. It didn't.

## Benchmarking and model quality

### 13. Quantized checkpoints that load "successfully" and generate garbage
- **Measured** on transformers 5.5.4 / sm_121: only BF16 and compressed-tensors `nvfp4-pack-quantized` produce coherent output through the HF path.
  int4 `pack-quantized`, block-FP8 and NVIDIA ModelOpt all report a successful load and emit noise. A benchmark would record a throughput number for a broken model.
- **Changed:** the benchmark suite refuses them before loading, keyed on the `(method, format)` pair, because the method alone covers both a working and a broken format.
  All of them serve correctly under vLLM.

### 14. Greedy decoding on an FP8 MoE isn't bit-stable across restarts
- The same prompt at temperature 0 gave a 1,047-token wrong answer and a 561-token right one on different server starts.
- **Lesson:** never calibrate a demo prompt on one run. Leave real `max_tokens` headroom.

### 15. A model maker's recommended sampling setting made things worse
- Qwen3.6's suggested `presence_penalty=1.5` *doubled* runaway-thinking cutoffs (4/12 vs 2/12) and median thinking length (1,397 vs 583 tokens).
- **Changed:** no presence penalty, an 8,192-token turn cap, and a one-time thinking-off retry.

### 16. A demo premise that only worked because of a bug
- "Local model fails, cloud succeeds" held only because the server ignored the persona's system prompt. Once that was fixed, the local 30B answered correctly.
- **Changed:** the premise was replaced with a question the local model gets wrong 3/3 times, consistently. Honest demos survive being re-run in front of a customer.

### 17. Small models are unreliable routers
- An 8B in a free-routing multi-agent chat fabricated teammates' output and ended early.
- **Changed:** deterministic graph orchestration (AutoGen GraphFlow). Verdicts read real tool events, never an agent's claim of success.

## Data, memory and tooling

### 18. Embedding thresholds aren't portable
- With MiniLM-L6-v2, a *relevant paraphrase* sits at cosine distance 0.5–0.8, not the ~0.3 often assumed. Recall thresholds were set from measured distances (0.70–0.80).

### 19. Video that passes every check and plays black
- diffusers' `export_to_video` silently falls back to MPEG-4 Part 2 (`mp4v`), which Chrome won't decode. On-box video ships as GIF.

### 20. NeMo AutoModel: the raw builder can't be saved
- `build_gpt2_model` lacks `save_pretrained`, which the recipe's checkpointer calls. Use `NeMoAutoModelForCausalLM.from_config(GPT2Config)`.
  LoRA recipes also need `val_every_steps > max_steps`, or full-dataset validation blocks the checkpoint save.

### 21. Operational footguns
- `pkill -f "<pattern>"` matches the shell running it when the pattern appears in its own command line. Kill and relaunch in separate commands.
- systemd strips double quotes inside `ExecStart`, so JSON arguments must be single-quoted.
- `StartLimitBurst` counts every start, including benchmark restarts. The switcher runs `reset-failed` before starting.
- Two Postgres instances on one box: a container publishing 5432 collided with the host's own Postgres. That is the most likely cause of a long-documented "password mismatch" (found, not yet changed).

---

### How these map to a production engagement

| Concern | Findings |
|---|---|
| Capacity planning and safety on unified memory | 1, 2, 3, 5, 7 |
| Day-2 operations: boot, restart, supervision | 2, 3, 4, 21 |
| Serving-stack validation before go-live | 6, 8, 9, 12 |
| Performance tuning backed by measurements | 10, 11, 15 |
| Benchmark integrity and honest PoV results | 13, 14, 16 |
| Agent and RAG design | 17, 18 |
