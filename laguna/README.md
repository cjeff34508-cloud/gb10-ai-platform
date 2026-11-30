# gb10-laguna — Poolside Laguna S-2.1 (NVFP4) on the GB10

The box's 7th project. **Laguna S-2.1 is a sole-tenant workload**: 92.9 GiB of weights on 128 GB
of unified memory. Nothing else heavy runs alongside it — there is barely room for this alone.

## The size everyone gets wrong

Published guides call this model "~71 GB". It is **92.9 GiB**. Reading the safetensors headers
shows why: only the MoE expert projections are NVFP4. `quantization_config.ignore` excludes
`q_proj`/`k_proj`/`v_proj`/`o_proj` and `lm_head`, so the checkpoint is ~57% BF16, ~38% packed U8,
~5% FP8 scales — partially quantized, not fully FP4. Never re-derive the memory budget from 71 GB.

Consequence: `--gpu-memory-utilization 0.8` gives a 95.2 GiB budget and leaves 0.3 GiB after
weights — the server cannot start. **0.92 is the floor that fits**, not a performance choice.
DFlash is downloaded but unused: its 2.1 GiB draft plus the loss of the FP8 KV cache does not fit.

| | |
|---|---|
| Model | `poolside/Laguna-S-2.1-NVFP4` — 118B total / 8B active MoE, 256 experts, top-10 |
| Size | **92.9 GiB** — NOT the ~71 GB every write-up claims; see below |
| Draft | `poolside/Laguna-S-2.1-DFlash-NVFP4` — downloaded but **not in use**, no room |
| Chat UI | **`http://localhost:8091`** — `laguna-webui.service` |
| Endpoint | `http://localhost:8003` — OpenAI **and** Anthropic compatible |
| Units | `laguna-vllm.service` + `laguna-webui.service` |
| Switcher | `~/proj-switch.sh laguna` |
| Secrets | `etc/vllm.env` (mode 600) — `VLLM_API_KEY`, `HF_TOKEN` |

## Why :8003 and not :8000

`gb10-switch.service` is defined to bind :8000 (currently disabled) and the retired nemotron-vllm
used :8000 too. :8003 stays clear of both.

## The one thing to check after any change

`bin/probe.sh`. A mismatched vLLM/parser stack does **not** error — it silently returns prose
instead of `tool_calls`, or token salad. `/v1/models` answering proves nothing. The probe checks
both wire formats because Cline uses the OpenAI one and Claude Code uses the Anthropic one, and
they take different paths through vLLM.

## No LiteLLM / claude-code-router needed

The usual recipe puts a translation proxy between Claude Code (Anthropic Messages API) and vLLM
(OpenAI API). **vLLM 0.27.1 does not need one.** It mounts an Anthropic-native router
unconditionally — `vllm/entrypoints/generate/api_router.py` calls `register_anthropic_api_router(app)`
(contrast the Cohere router, which is gated behind `VLLM_ENABLE_COHERE_API`) — serving
`POST /v1/messages` and `POST /v1/messages/count_tokens` directly.

## Image choice

Stock `vllm/vllm-openai:v0.27.1`, already on the box. Laguna needs vLLM >= 0.25; the community
recipes build a custom v0.25.1 image because stock 0.25.1 lacked the parsers, but 0.27.1 already
ships `poolside_v1_reasoning_parser.py` and `poolside_v1_tool_parser.py`. No custom build.

## Footguns

- **`CUTE_DSL_ARCH=sm_121a` is mandatory.** Without it the NVFP4 MoE breaks *silently*.
- **`"method":"dflash"` is mandatory** in `--speculative-config`; a generic draft config crashes at
  boot with a layer-name collision.
- **`--gpu-memory-utilization` alone does not bound the footprint** — vLLM fills the remainder with
  KV blocks. `--kv-cache-memory` is pinned at 20 GiB for this reason. (This is the lesson the
  nemotron unit recorded after hitting 111.4 GiB resident and swapping.)
- **0.8, not the model card's 0.85** — unified-memory OOM wedges the whole machine, not just the
  process.
- **DFlash is reported to crash at vLLM's default `--max-num-seqs 256`.** Currently pinned to 4.
- **Deep context + speculative decoding has been reported to hard-hang the box.** Test long context
  before raising concurrency.
- Sources conflict on whether DFlash tolerates a quantized KV cache, so `--kv-cache-dtype` is
  deliberately unset.

## KV math (from the model's own config.json)

48 layers = 12 `full_attention` + 36 `sliding_attention` (window 512). Only the 12 global layers
grow with context: `12 x 8 KV heads x 128 head_dim x 2 (K+V) x 2 B` = **48 KiB/token**, so one full
131072-token sequence costs ~6.3 GiB. The 36 sliding layers are capped at ~72 MiB total. A 20 GiB
pool therefore holds ~3 full-length sequences, which matches `--max-num-seqs 4`.

## Tuning ladder (not yet climbed)

Baseline ~19 tok/s single-stream; DFlash should reach ~31 tok/s (reported up to ~53 on code).
Raise ONE variable at a time, re-running `bin/probe.sh` and watching `free -g` after each:

1. `--max-num-seqs` 4 -> 8 -> 32
2. `--max-model-len` 131072 -> 262144 (model natively supports 1048576)
3. `num_speculative_tokens` 7 -> 15
4. `--gpu-memory-utilization` 0.8 -> 0.85 **last**, and only with `--kv-cache-memory` still pinned

## VS Code

**Claude Code** — `bin/claude-laguna` sets `ANTHROPIC_BASE_URL` etc. for one session and execs
`claude`. Deliberately NOT `~/.claude/settings.json`, which would redirect every session including
the Anthropic-backed one.

**Cline** (`saoudrizwan.claude-dev`) — OpenAI Compatible provider, Base URL `http://localhost:8003/v1`,
Model ID `laguna-s-2.1`, API key from `etc/vllm.env`. The key lives in VS Code secret storage, so it
must be entered in Cline's own settings UI — it cannot be pre-seeded from a file.

## Boot policy

As of 2026-09-01 this is the **only** GPU workload enabled at boot. Everything from the nemotron and
qwen stacks was disabled (9 user units) and every `restart: unless-stopped` container policy was
cleared (6 containers), after those two mechanisms independently auto-started and collided.

## Web UI (:8091)

`webui/server.py` — **stdlib only, no venv**, following `switch_server.py` rather than the nemotron
web UI (866 lines with its own venv, coupled to memd/pgvector). With 93 GiB of weights resident
there is ~6 GB of headroom, so the UI has to stay tiny; it costs well under 100 MiB.

- Streams via SSE, relaying vLLM's frames verbatim.
- Puts `reasoning_content` in a collapsible "thinking" block, separate from the answer — without
  this the chain-of-thought reads as the reply.
- A **reasoning toggle** flips `enable_thinking` per request (on = better/slower, off = terse).
- The API key is read server-side from `etc/vllm.env` and never reaches the browser.
- Deliberately not `BindsTo=laguna-vllm.service`: the page is useful while the model loads, showing
  a red dot rather than a connection-refused error.

**Do not browse :8003** — vLLM has no root page (bare 404) and `/v1/*` returns 401, because a
browser cannot send the `Authorization: Bearer` header. :8091 is the human-facing port.
