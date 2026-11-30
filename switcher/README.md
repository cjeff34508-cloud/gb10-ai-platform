# gb10-switch — the GB10 project launcher on :8000

Always-on web page that shows every GPU project on the box and switches between them.
`gb10-switch.service` (the page) and `gb10-default.service` (the boot default) are both
**enabled at boot** as of 2026-09-01.

## THE BOX RULE: one model at a time (enforced since 2026-09-21)

Only one model may be loaded on the GPU. Enforced in three places:
1. **`one-model-guard.sh`** runs before EVERY model launch: `ExecCondition=` in `markets-vllm`,
   `laguna-vllm`, `nemotron-vllm` (a refusal *skips* the unit — never "failed", so `Restart=` and
   nemotron's health timer cannot loop on it), and immediately before `docker run`/`docker start` in
   every serve script (agent-stack personas/spec-decode, qwen-hermes qwen/qwen38/coder/llama,
   nemotron, `demo.sh ensure_30b`, `qwen-hermes.commands.sh`). It waits ≤60 s for a handoff, then
   refuses and names what holds the GPU. Emergency bypass: `ONE_MODEL_GUARD=off`.
2. **`proj-switch.sh`** stops every other project (the agentic branch now also stops Laguna and
   nemotron), and `_wait_gpu_clear` **aborts the switch** on timeout instead of starting anyway.
3. **No auto-restart:** every model serve script now uses `--restart no` (was `unless-stopped`, which
   re-armed boot auto-start whenever a container was re-created); `~/ollama-spark` compose `restart: "no"`.

Not guardable: a hand-typed `docker start <existing model container>` outside the switcher, gb10-demo's
in-process HF models, and gb10-nemo training — use `proj-switch.sh` for all of them.

## Projects

| id | project | card links to | ready probe | model probe |
|---|---|---|---|---|
| `demo` | gb10-demo | :8501 | tcp 8501 | — |
| `agent` | agent-stack | :8600 | tcp 8600 | personas tcp 8505 |
| `agentic` | gb10-agentic | :8610 | tcp 8610 | personas tcp 8505 |
| `hermes` | qwen-hermes | :8502 | tcp 8502 | http 8503 `/v1/models` |
| `nemotron` | gb10-nemotron | :8090 | tcp 8090 | http **8001** `/v1/models` (gateway) |
| `laguna` | gb10-laguna | :8091 (chat UI) | tcp 8091 | http 8003 `/health` |
| `markets` | gb10-markets | :8620 (Market Desk) | tcp 8620 | http 8504 `/v1/models` + data: http 8621 `/health` |

`gb10-markets` (added 2026-09-21) also owns three **CPU-only timers that stay enabled at boot and keep
running whichever project is active** (`markets-poll`, `markets-eod`, `markets-news`: quotes/alerts every 15 min in
US market hours, bars + scoring + daily brief at 16:40 ET, news every 30 min). The markets branch also starts
`newsd` (:8623). They never touch the GPU; the brief is
recorded "pending" if the model is down and written on the next `proj-switch.sh markets`. It also starts `nemomem-pg` + `markets-memd` (:8622, memory) and
`reset-failed`s markets-vllm before starting (StartLimitBurst counts every start). Its UI runs
as `uvicorn desk:app` so the `pkill -f "uvicorn server:app"` stop patterns below never match it.

`gb10-nemo` is intentionally absent: it is a CLI-first project with no long-running service or
port, so it has nothing for the page to probe or link to.

## "Start automatically on reboot"

Each card has a checkbox. **They are mutually exclusive** — one GPU means one default. Ticking a
box unticks the rest; unticking leaves the GPU idle at boot, which is the safe default.

- The page only **records** the choice, in `default.json` (`{"default": "laguna"}` or `null`).
- `gb10-default.service` **acts** on it once per boot, via `apply-default.sh`.
- They are separate units on purpose: restarting the web page must never re-trigger a switch.

API: `GET /api/default`, `POST /api/default {"id": "laguna"}` or `{"id": null}`.
`/api/status` also carries the current `default`, so the page needs only one poll.

## Every switch stops the other models first

`proj-switch.sh` calls `_stop_all_except <id>` and then **`_wait_gpu_clear`**, which polls
`nvidia-smi` until no compute apps remain (bounded, ~3 min, then warns and proceeds).

This gate exists because stopping a unit returns as soon as docker accepts the stop — the GPU
allocation is not released until the engine process actually exits, which takes tens of seconds for
a large model. Starting Laguna (~71 GiB) into memory the outgoing model has not yet released OOMs
the box, and a unified-memory OOM wedges the whole machine, not just the process.

`agentic` is deliberately exempt: it runs ON the agent-stack's already-loaded personas (:8505), so
the GPU is expected to stay busy through that switch.

## Port note

The launcher owns **:8000**. `nemotron-vllm`'s host publish was moved 8000 -> **8005** on
2026-09-01 so the two could coexist. That is invisible to the nemotron stack: the gateway reaches
vLLM by container name over `gb10nem-net`, and clients are supposed to use the gateway on :8001
anyway. :8005 is debug-only.

## History

Before this, only demo/agent/agentic/hermes were listed, the launcher was `disabled`, and nothing
arbitrated at boot. On 2026-08-25 two stacks (nemotron and qwen) auto-started independently and
collided, filling 109 of 121 GB. The boot policy is now: **the launcher starts, and exactly one
model starts — the ticked one, or none.**
