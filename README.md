# GB10 AI Platform

**How one Dell Pro Max GB10 runs eight AI workloads safely, one at a time.** This repo holds the
platform layer underneath the other GB10 projects: the project switcher, the guard that enforces one
model on the GPU, a protocol-repair gateway for a reasoning model, model probes, an on-box RAG
service, and the NVIDIA NeMo lifecycle (pretrain → fine-tune → guardrails).

**The centrepiece is [FINDINGS.md](FINDINGS.md):** 21 field findings, each written as symptom → root cause → change → verification.
They are the problems that sink an AI proof-of-value in week two: a whole-box hang from unified-memory
over-commit, a published model size that was 22 GiB wrong, a reasoning model returning empty answers,
and quantized checkpoints that "load successfully" and generate garbage.

[![CI](https://github.com/cjeff34508-cloud/gb10-ai-platform/actions/workflows/ci.yml/badge.svg)](../../actions)

![Project switcher](docs/screens/switcher.png)

## What's here

| Directory | What it does | Why it matters |
|---|---|---|
| [`switcher/`](switcher/) | Always-on web launcher (`:8000`) and `proj-switch.sh`: stop everything, wait for the GPU to clear, start one project, probe readiness | One desk-side box behaves like a managed multi-tenant platform |
| [`switcher/one-model-guard.sh`](switcher/one-model-guard.sh) | Runs as systemd `ExecCondition` before every model launch. Refuses while anything holds the GPU (exit 75 = *skip*, not *fail*) | Turned a hard-hang risk into an enforced rule: 629 samples, never two models |
| [`gateway/`](gateway/) | OpenAI-compatible proxy that promotes `reasoning` into `content` when a reasoning model leaves it null (JSON and SSE) | Empty replies went from 4 in 6 to 0 in 6, with no client changes |
| [`laguna/`](laguna/) | Probe + unit for a 118B-total / 8B-active coding MoE that serves VS Code (OpenAI) and Claude Code (Anthropic) wire formats | The probe catches silent parser failures that `/v1/models` never shows |
| [`nemotron/`](nemotron/) | Serve + health-check + sandbox recovery for Nemotron 3.5 Lightning NVFP4 at 512K context | Supervised by systemd, with a 5-min health timer |
| [`nemo/`](nemo/) | NVIDIA NeMo lifecycle on sm_121: pretrain a nanoGPT from scratch (loss 10.85 → 3.82), LoRA fine-tune OLMo-2-1B on SQuAD (4.13 → 0.09), NeMo Guardrails (topical, input and output rails) | The full customize-and-govern story, with NVIDIA's own stack |
| [`rag/`](rag/) | bge-m3 (CPU) → pgvector over every project's docs, exposed to agents as an MCP tool with citations | The box can answer questions about itself, grounded in its own repos |
| [`bin/mem_guard.sh`](bin/mem_guard.sh) | Free-memory gate before any heavy launch | Refuse before allocating; never hope |

## Operating model

```mermaid
flowchart TB
  user([Operator / browser]) --> sw["switcher :8000<br/>(always on, CPU)"]
  sw -->|proj-switch.sh <project>| stop[stop every other project<br/>incl. supervisors + timers]
  stop --> gate{"GPU clear?<br/>_wait_gpu_clear"}
  gate -- no, timeout --> abort[abort the switch]
  gate -- yes --> start[start ONE model unit]
  start --> guard{"one-model-guard.sh<br/>ExecCondition"}
  guard -- busy --> skip[unit skipped · exit 75<br/>no restart loop]
  guard -- clear --> vllm[vLLM container] --> probe[readiness probe<br/>/v1/models or /health]
  timers["CPU-only timers<br/>(market polling, news, memory distillation)"] -.keep running.-> any[(any tenant)]
```

**Boot policy:** the switcher starts at boot, plus exactly one model, chosen by a checkbox (`default.json`).
All other model units are disabled, and every container restart policy is cleared. CPU-only timers keep
running whichever project holds the GPU.

| Project (switchable) | Model | Port |
|---|---|---|
| [gb10-market-desk](https://github.com/cjeff34508-cloud/gb10-market-desk) | Qwen3.6-35B-A3B-FP8 + MTP | 8620 |
| [gb10-agent-workforce](https://github.com/cjeff34508-cloud/gb10-agent-workforce) | Qwen3-8B + 2 LoRA + draft | 8600 / 8610 |
| [gb10-demo](https://github.com/cjeff34508-cloud/gb10-demo) | in-process HF benchmarks | 8501 |
| Sovereign assistant (`nemotron/`) | Nemotron 3.5 Lightning NVFP4, 512K | 8090 |
| Local coding model (`laguna/`) | Laguna S-2.1 NVFP4 | 8003 |

> The switcher's `PROJECTS` registry and `proj-switch.sh` describe the original box layout
> (`~/gb10-*` directories). They are a reference implementation: edit the registry for your own paths.

## Testing

```bash
pip install -r requirements-dev.txt && pytest     # 11 offline tests
```

The tests cover the gateway repair (unit, JSON and SSE streams, never-overwrite, error pass-through) and the
one-model guard against a fake `nvidia-smi` (free → launch, busy → exit 75, bypass). Live checks on the box:
`laguna/probe.sh`, `nemotron/healthcheck.sh`, `nemo/guardrails/test_battery.py`.

## Status, stated honestly

- **Laguna doesn't start as configured today.** At util 0.92 it needs 111.9 GiB free, and ~111.2 GiB is available
  while a VS Code session runs. The fix candidates are in [FINDINGS.md #7](FINDINGS.md).
- Everything else here was verified on the box. Each component's README says when, and how.

## Part of the GB10 portfolio

| Repo | What it proves |
|---|---|
| [gb10-market-desk](https://github.com/cjeff34508-cloud/gb10-market-desk) | End-to-end AI solution: serving, tools, data pipelines, memory, governance |
| [gb10-demo](https://github.com/cjeff34508-cloud/gb10-demo) | Workload sizing + TCO across the Dell XE line, measured honestly |
| [gb10-agent-workforce](https://github.com/cjeff34508-cloud/gb10-agent-workforce) | Multi-agent system with LoRA specialists, sandboxing and governed cloud escalation |
| **gb10-ai-platform** (this) | Platform ops: one-model guard, project switcher, protocol-repair gateway, findings |

MIT licensed. Built on a Dell Pro Max GB10 (NVIDIA Grace Blackwell, 128 GB unified memory).
