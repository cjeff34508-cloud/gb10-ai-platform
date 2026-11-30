# GB10 Sovereign AI Assistant

Nemotron 3.5 Lightning 30B-A3B (NVFP4) on vLLM, with a 512K context window, sandboxed
agents, and a web UI. Everything runs on this box.

**Open the UI: <http://localhost:8090>** (or `http://gb10.local:8090` from the LAN).

---

## What is running

| Service | Port | Unit | What it is |
|---|---|---|---|
| `nemotron-vllm` | 8000 | `nemotron-vllm.service` | the model. vLLM 0.27.1, NVFP4, 512K ctx, DSpark speculative decoding |
| `nemotron-gateway` | 8001 | `nemotron-gateway.service` | OpenAI-compatible proxy. **Point clients here, not at 8000** |
| `gb10nem-webui` | 8090 | `gb10nem-webui.service` | the chat UI |
| `memd` | 8002 | `nemomem-memd.service` | file uploads + long-term memory (loopback only) |
| `netgate` | 8003 | `netgate.service` | filtered internet for the chat *and* the agents (docker bridge only) |
| `netgate-searxng` | 8004 | docker `restart: unless-stopped` | local metasearch behind netgate's `/search` |
| `nemomem-pg` | 5433 | docker `restart: unless-stopped` | pgvector store for that memory |
| health check | — | `gb10nem-health.timer` | every 5 min → `logs/health.log` |
| distillation | — | `nemomem-distill.timer` | hourly: turns → durable facts |
| `main-assistant` | 18789 | OpenShell sandbox | OpenClaw agent — conversation |
| `hermes-agent` | 8642 | OpenShell sandbox | Hermes agent — **use this one for tool work** |

All user units with `Linger=yes`, so they start at boot with nobody logged in.

### Why there is a gateway in front of the model

On long prompts this model often returns its answer in the `reasoning` field and leaves
`content` **null** — measured at 4 out of 6 identical calls. Any client that reads
`message.content` (VS Code extensions, most chat UIs, agent frameworks) then shows an
empty reply and looks broken. The gateway detects that and moves the answer into
`content`. Through the gateway: 0 of 6 empty.

**So: always use `:8001`. Never wire anything to `:8000` directly.**

---

## Start / stop

    # everything
    systemctl --user start   nemotron-vllm nemotron-gateway gb10nem-webui
    systemctl --user stop    gb10nem-webui nemotron-gateway nemotron-vllm

    # status at a glance
    ~/gb10-nemotron/bin/healthcheck.sh

    # the model takes ~4 minutes to cold start — this is normal, watch it:
    docker logs -f nemotron-vllm

    # restart just the model (takes the UI's backend down with it for ~4 min)
    systemctl --user restart nemotron-vllm

Logs: `docker logs nemotron-vllm`, `docker logs nemotron-gateway`,
`journalctl --user -u gb10nem-webui -f`, and `~/gb10-nemotron/logs/health.log`.

---

## The memory budget, and the one flag that controls it

Requirement was ≤110 GiB of the 128 GiB unified pool. **Measured: 56.3 GiB with the model
loaded, 57.6 GiB with two agent sandboxes running.**

`--gpu-memory-utilization` **does not bound memory.** vLLM claims that fraction and fills
whatever remains with KV cache. At 0.91 unbounded it took 111.4 GiB and pushed 6.3 GiB into
swap. `--max-model-len` does not help either — it caps one request, not the pool.

`--kv-cache-memory=25769803776` (24 GiB) is the actual lever. vLLM says so in its own log:

> *reserved 24.0 GiB memory for KV Cache as specified by kv_cache_memory_bytes config and
> skipped memory profiling. This does not respect the gpu_memory_utilization config.*

That 24 GiB buys **7,054,705 KV tokens** — 13.5× concurrency at full 512K context. Long
context is unusually cheap on this model (~5.2 KiB/token) because only 6 of its 52 layers
are attention; the other 46 are Mamba/MoE and hold no KV.

**If you change one thing in `nemotron-vllm.service`, do not let it be that flag.**

### If it OOMs

In order: drop `--max-num-seqs` 8 → 4; then `--gpu-memory-utilization` 0.85 → 0.80; only
as a last resort reduce `--max-model-len`, and say so, because that is the 500K requirement.

---

## Internet access

Full detail in [`docs/NETWORK.md`](docs/NETWORK.md). The short version:

**In the chat on :8090, just ask.** It has `web_search` and `web_fetch` and decides when
to use them — *"what's the weather in Dallas?"* searches, reads AccuWeather and answers in
under 7 seconds. Every tool call is shown above the answer, live and on reload, so you can
see the sources. Up to **10** rounds per question — a two-product comparison across three
sites took 10 calls in 43 s. When the budget runs out it answers from what it gathered and
says what it could not confirm.

**In a sandbox:**

    /sandbox/bin/web search "gb10 memory bandwidth"    # no API key needed
    /sandbox/bin/web get https://example.com/page

Both routes go through `netgate` on `:8003`, which blocks outbound secrets (API keys,
cards, SSNs), redacts identifiers (emails, phones, `/home` paths, LAN IPs) in both
directions, and logs to `logs/netgate.jsonl`. Agents cannot bypass it — direct connections
are refused by the sandbox's network namespace.

Applied to `hermes-agent`. To give `main-assistant` the same:

    nemoclaw main-assistant policy-add --from-file ~/gb10-nemotron/etc/policy-netgate.yaml --yes

---

## Files and memory

Full detail in [`docs/MEMORY.md`](docs/MEMORY.md). The short version:

**Upload** with the 📎 button, drag-and-drop, or paste. Text, code, markdown, JSON, CSV,
PDF, DOCX. Each file gets a chip marked **whole** or **excerpts**:

- **whole** — under 100K tokens, the entire document goes in front of the model every
  message. With a 512K window, reading all of a document beats retrieving from it.
- **excerpts** — over that, chunked into pgvector and retrieved by relevance.

Every upload is also pushed to `hermes-agent:/sandbox/uploads/` so the agent can work on
the same file. Best-effort — a sandbox that is down does not fail the upload.

**Memory** is on by default. Every turn is embedded; hourly distillation folds them into
durable facts the model writes about you; both are recalled into later conversations,
including brand-new ones. What was recalled is printed above each reply. The sidebar
MEMORY panel lists every fact and deletes any of them on click; `capture: off` excludes
one conversation from being stored.

    curl -s localhost:8002/stats | python3 -m json.tool   # what it holds
    systemctl --user list-timers nemomem-distill.timer

**If `memd` is down, chat still works** — it just forgets. That is why the health check
calls it WARN, not FAIL.

---

## Agents

Full detail in [`docs/AGENTS.md`](docs/AGENTS.md). The short version:

    nemoclaw list                                  # what exists
    nemohermes <name> exec --timeout 120 -- <cmd>  # run something in a sandbox
    nemoclaw <name> destroy --yes                  # remove one

Spawning a new agent is one command (in `docs/AGENTS.md`), takes 3–8 minutes, and costs
**no extra model memory** — all agents share the one vLLM through the gateway.

**Use `hermes-agent` for anything involving files or commands.** Given an identical
multi-step task, Hermes completed it correctly in 11 local model calls; OpenClaw refused
to invoke its own filesystem tools. That is a harness quirk, not a model limitation — the
model tool-calls correctly when driven directly. See `docs/AGENTS.md`.

---

## VS Code

See [`docs/VSCODE.md`](docs/VSCODE.md). Base URL `http://gb10.local:8001/v1`, model
`nemotron-3.5-lightning`, any non-empty API key.

**Set max output tokens ≥ 4096.** This model thinks for 250–1200 tokens before answering;
a small cap consumes the budget on thinking and returns a blank reply.

---

## Sovereignty

**This changed on 2026-08-13.** The agents now have full internet access, on purpose. The
claim below is still true of *inference* and false of *agents*, and the distinction is the
whole point — see [`docs/NETWORK.md`](docs/NETWORK.md).

**The model still talks to nobody on its own.** Inference makes no outbound connection: the weights are local, `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1`
are set, and memd embeds on-box with `HF_HUB_OFFLINE=1`. Your prompts and your documents
do not leave this machine. That was verified with a packet capture, proven functional by a
deliberate control call to `example.com` which it caught.

**The chat and the agents reach the internet through a filter, when they choose to.** A
question the model answers from its weights makes no network call at all; a question that
needs current information makes one you can see in the transcript. They have one allowed destination
— `netgate` on the docker bridge — which makes the real request on their behalf, blocks
outbound credentials and financial identifiers, redacts emails / phone numbers / `/home`
paths / LAN addresses in both directions, and logs every action to
`logs/netgate.jsonl`. An agent cannot bypass it: direct connections are refused by the
sandbox's network namespace, verified at `000`.

So the honest summary is: **your data stays local; your agents can read the web.** If you
need the old absolute claim back for a demo, `systemctl --user stop netgate` restores it —
the agents lose web access and nothing else changes.

- vLLM runs with `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1`; no usage-stats file exists.
- Agent sandboxes force all supervised traffic through an enforcing proxy and allowlist
  **endpoints per binary**. `curl` can reach github.com; `curl` cannot reach pypi.org even
  though pip can. `example.com`, `api.openai.com`, `api.anthropic.com` are all blocked.
- `openclaw-pricing` was **removed** from `main-assistant` — it allowlisted `openrouter.ai`
  for pricing metadata a local model has no use for. Verified blocked afterwards.
- The model downloads are done. Nothing needs the internet at runtime.

**Remaining deliberate egress**, from the `balanced` policy tier you chose: npm, PyPI,
Hugging Face, GitHub/ghcr, brew, and `clawhub.ai` (built into OpenClaw's base policy, not a
removable preset). These exist so agents can install packages, and they bypass netgate —
they are separate allowlist entries, not routed through the filter. To close them:

    nemoclaw <name> policy-remove npm --yes      # and pypi, huggingface, brew

**`docker exec` bypasses all of this.** It starts a process outside the OpenShell
supervisor, with no proxy env, so the policy does not apply. Never use it to test policy.

### Credentials

Per your instruction, keys on this box are not treated as sensitive — it is on a private
subnet with no outside access. `VLLM_API_KEY` exists in `etc/vllm.env` (mode 600) and is
kept only because it was already wired; note that vLLM prints it into its own startup log,
so `docker logs nemotron-vllm` shows it. No rotation or scrubbing is configured.

---

## Files

    ~/gb10-nemotron/
      ASSISTANT-README.md     this file
      bin/serve-nemotron.sh   manual model launch (systemd is the supported path)
      bin/healthcheck.sh      health check, also run by the timer
      etc/vllm.env            VLLM_API_KEY + HF_TOKEN, mode 600
      models/hf/              22 GB HF cache — the model weights
      gateway/                the :8001 proxy (app.py, Dockerfile)
      webui/                  the :8090 UI (server.py, static/, .venv, data/chats.db)
      memd/                   the :8002 memory service (app.py, .venv)
      netgate/                the :8003 web filter (app.py, filter.py, web, .venv)
      sql/schema.sql          pgvector schema for the memory store
      data/uploads/           original bytes of every uploaded file
      pgdata/                 the nemomem-pg database
      docs/CHECKPOINT.md      every verified measurement, phase by phase
      docs/AGENTS.md          spawn/destroy agents, and the gotchas
      docs/MEMORY.md          uploads, recall, distillation, tuning
      docs/NETWORK.md         agent internet access and the PII filter
      docs/VSCODE.md          VS Code wiring
      logs/                   onboarding logs, health.log

Units live in `~/.config/systemd/user/`.

### The previous build

`~/gb10-lab` was the earlier version of this stack. It is archived at
`~/checkpoints/gb10-lab-teardown-20260813-101705/` (3.3 GB, weights excluded because they
were moved here rather than re-downloaded) with a `RESTORE.md`. Other projects on this box
— `gb10-demo`, `gb10-agent-stack`, `gb10-agentic`, `gb10-nemo`, `qwen-hermes` — were left
untouched.

---

## Gotchas

- **Blank replies** = max-tokens too low. This model thinks first. Keep it ≥ 4096.
- **`content` is null** on long prompts. That is what `:8001` is for. Use it.
- **The field is `message.reasoning`**, not `reasoning_content`.
- **First agent turn fails** with "scope upgrade pending approval" →
  `openclaw devices list` then `openclaw devices approve <requestId>`.
- **Agent config changes need `docker restart` of the sandbox container.**
  `nemoclaw <name> recover` does not restart the agent process, despite appearances.
- **`main-assistant` reports "unhealthy"** in `docker ps`. Cosmetic — its healthcheck exits
  1 with no output. Verified serving requests while unhealthy.
- **Cold start is ~4 minutes.** `TimeoutStartSec=900` exists so systemd does not kill it
  mid-load and restart forever.
- **`openshell sandbox upload` DEST is a file path, not a directory.** Give it
  `/sandbox/uploads/name.pdf`; give it `/sandbox/uploads` and it overwrites that path
  with the file's bytes. `sandbox exec` likewise needs `-n NAME`, not a bare name.
- **Recall distance ceilings are measured, not guessed** — MiniLM puts relevant
  paraphrases at 0.5–0.8. See `docs/MEMORY.md` before tightening them.
