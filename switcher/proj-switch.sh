#!/usr/bin/env bash
# =============================================================================
# proj-switch.sh — flip the single GB10 GPU between the demo projects.
# ONE heavy GPU workload at a time; switching stops the other projects first.
#
#   proj-switch.sh demo     -> gb10-demo         (Streamlit :8501)
#   proj-switch.sh agent    -> gb10-agent-stack  (web GUI :8600 + personas :8505)
#   proj-switch.sh agentic  -> gb10-agentic      (workforce GUI :8610, reuses personas :8505)
#   proj-switch.sh hermes   -> qwen-hermes       (dashboard :8502 + vLLM :8503)
#   proj-switch.sh nemotron -> gb10-nemotron     (web UI :8090 + gateway :8001)
#   proj-switch.sh laguna   -> gb10-laguna       (chat UI :8091 + vLLM :8003)
#   proj-switch.sh markets  -> gb10-markets      (Market Desk UI :8620 + vLLM :8504 + marketd :8621)
#   proj-switch.sh status   -> what's running
#   proj-switch.sh down     -> stop all (GPU idle)
#
# Notes: the NemoClaw guardrails sandbox is left running (uses ~0 GPU, finicky to
# restart). gb10-demo loads its models lazily on first use; the agent-stack's
# personas take ~2 min to load after the switch, and qwen-hermes' vLLM takes
# ~1-3 min to load weights (it binds :8503 long before it can serve).
#
# hermes is started/stopped at RUNTIME ONLY — deliberately not via qwen-hermes'
# stack-up.sh/stack-down.sh, which also systemctl enable/disable the dashboard
# and would rewrite what the box starts at next boot. Set the boot default
# yourself with `systemctl --user enable|disable qwen-hermes-dashboard`.
# =============================================================================
set -uo pipefail
DEMO_DIR="$HOME/gb10-demo"
AGENT="$HOME/gb10-agent-stack/scripts/demo.sh"
HERMES="$HOME/qwen-hermes"

_up(){ ss -tlnH "sport = :$1" 2>/dev/null | grep -q LISTEN; }

_stop_demo(){ pkill -f "streamlit run" 2>/dev/null || true; }

_stop_agent(){
  pkill -f "uvicorn server:app" 2>/dev/null || true          # agent web GUI :8600
  bash "$AGENT" down          >/dev/null 2>&1 || true         # heavy vLLM models
  docker stop open-webui >/dev/null 2>&1 || true             # light svc
  # agentmem-pg (pgvector) is LEFT RUNNING like the sandbox: ~0 GPU, loopback, and now shared by
  # BOTH the agent-stack memory AND the qwen-hermes RAG (search_gb10_docs). Stopping it would break
  # the RAG on the hermes project. It carries --restart unless-stopped, so it also survives reboot.
}

_stop_hermes(){
  # stop, NOT disable — leave the boot default alone
  systemctl --user stop qwen-hermes-dashboard.service >/dev/null 2>&1 || true  # UI :8502
  # BOTH names on purpose: the container was renamed qwen-vllm -> qwen38-vllm when the project
  # moved to Qwen3.8-27B-FP8, and this function still said qwen-vllm — so the switcher silently
  # could not stop Qwen at all. Keep both so old and current containers are covered.
  docker stop qwen-vllm   >/dev/null 2>&1 || true                              # vLLM :8503 (legacy name)
  docker stop qwen38-vllm >/dev/null 2>&1 || true                              # vLLM :8503 (current)
}

# Laguna is a systemd-managed container (laguna-vllm.service), so stop the UNIT, not the container:
# stopping the container directly would leave Restart=on-failure to bring it straight back.
_stop_laguna(){
  systemctl --user stop laguna-webui.service >/dev/null 2>&1 || true   # chat UI :8091
  systemctl --user stop laguna-vllm.service  >/dev/null 2>&1 || true   # vLLM   :8003
}

# gb10-nemotron: units first, then its always-on support containers. The health TIMER must be
# stopped too — it re-launches nemotron-vllm within 6 minutes otherwise, which is exactly how this
# box ended up running two models at once on 2026-08-25.
_stop_nemotron(){
  systemctl --user stop gb10nem-health.timer >/dev/null 2>&1 || true   # resurrects vLLM if left on
  systemctl --user stop nemomem-distill.timer >/dev/null 2>&1 || true
  systemctl --user stop gb10nem-webui.service nemomem-memd.service netgate.service \
                       nemotron-gateway.service nemotron-vllm.service >/dev/null 2>&1 || true
  docker stop nemomem-pg netgate-searxng >/dev/null 2>&1 || true
}

# THE SAFETY GATE. Every project below calls this after stopping the others and BEFORE starting
# anything. Stopping a unit returns as soon as docker accepts the stop; the GPU allocation is not
# released until the engine process actually exits, which takes tens of seconds for a large model.
# Starting Laguna (~71 GiB) into memory the outgoing model has not yet released OOMs the box — and
# a unified-memory OOM wedges the whole machine, not just the process. Bounded so a stuck engine
# cannot hang the switcher forever; on timeout the switch ABORTS (box rule: one model at a time).
_wait_gpu_clear(){
  local tries=${1:-90} n
  for _ in $(seq 1 "$tries"); do
    # grep -c already prints 0 (and exits 1) when there are no matches, so a `|| echo 0` fallback
    # would append a SECOND zero and make this "0\n0" — which fails [ -eq ] as a non-integer.
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    [ "$n" -eq 0 ] && return 0
    sleep 2
  done
  # Box rule (2026-09-21): only one model at a time. Never "start anyway" — abort the switch and say
  # what is still holding the GPU. (Model launches are also guarded by gb10-switch/one-model-guard.sh;
  # this closes the raw `docker start` paths, e.g. hermes' qwen-vllm.)
  echo "  ! ABORTING switch: GPU still busy after $((tries*2))s — only one model may run at a time:" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/      /' >&2
  exit 1
}

# gb10-markets: three user units. The CPU-only timers (markets-poll / markets-eod) are deliberately
# NOT stopped — they never touch the GPU and must keep tracking alerts whichever project is active.
# netgate + netgate-searxng are nemotron's and are stopped by _stop_nemotron; the markets branch
# starts them again for its own web_search.
# Split into model vs CPU halves because of the A2A handoff (Workstream A): gb10-agentic's Analyst
# node delegates to the markets-analyst agent (:8624), which answers from marketd (:8621) and newsd
# (:8623). Those are CPU-only, so the agentic branch stops markets' MODEL and keeps its DATA — if it
# stopped everything, the handoff would have nothing to talk to exactly when it is being demoed.
_stop_markets_model(){
  systemctl --user stop markets-vllm.service >/dev/null 2>&1 || true                    # vLLM :8504 (GPU)
}
_stop_markets_cpu(){
  systemctl --user stop markets-webui.service marketd.service markets-memd.service \
      newsd.service markets-a2a.service >/dev/null 2>&1 || true   # :8620 / :8621 / :8622 / :8623 / :8624
}
_stop_markets(){ _stop_markets_cpu; _stop_markets_model; }

# gb10-agentic's only own process is its GUI (:8610). Its model tier IS the agent-stack's
# personas (:8505) + MCP servers + sandbox — those are handled by _stop_agent, not here.
_stop_agentic(){ pkill -f "uvicorn webui.server:app" 2>/dev/null || true; }

# stop every project except $1 (empty = stop all)
_stop_all_except(){
  local keep="${1:-}"
  [ "$keep" = demo    ] || _stop_demo
  [ "$keep" = agent   ] || _stop_agent
  [ "$keep" = hermes  ] || _stop_hermes
  [ "$keep" = agentic ] || _stop_agentic
  [ "$keep" = laguna  ] || _stop_laguna
  [ "$keep" = nemotron ] || _stop_nemotron
  [ "$keep" = markets ] || _stop_markets
}

case "${1:-status}" in
  demo|gb10-demo)
    _stop_all_except demo; _wait_gpu_clear
    ( cd "$DEMO_DIR/webui" && setsid bash launch.sh >"$DEMO_DIR/webui/streamlit.log" 2>&1 </dev/null & )
    echo "→ switching to gb10-demo (:8501); models load on first use" ;;

  agent|agent-stack|gb10-agent-stack)
    _stop_all_except agent; _wait_gpu_clear
    docker start agentmem-pg open-webui >/dev/null 2>&1 || true
    bash "$AGENT" gui        >/dev/null 2>&1 || true           # web GUI :8600 (detached)
    # Drive the swap through the GUI's own API, not `demo.sh set` directly: /api/control/set is the
    # sole writer of webui/state.json, so shelling demo.sh here would leave the GUI showing a stale
    # active agent. Wait for :8600 to answer first, else fall back to the direct call.
    for _ in $(seq 1 20); do curl -sf -m 2 http://localhost:8600/healthz >/dev/null 2>&1 && break; sleep 1; done
    curl -sf -m 5 -X POST http://localhost:8600/api/control/set \
         -H 'Content-Type: application/json' -d '{"agent":"stacy"}' >/dev/null 2>&1 \
      || bash "$AGENT" set legal >/dev/null 2>&1 || true        # personas 8B :8505 (Stacy/Marco)
    echo "→ switching to gb10-agent-stack (GUI :8600 + personas :8505, ~2 min to load)" ;;

  agentic|gb10-agentic|workforce)
    # gb10-agentic runs ON the agent-stack's model tier: keep personas (:8505) + the sandbox,
    # stop everything else. Do NOT use _stop_all_except (it would stop :8505 via _stop_agent).
    _stop_demo; _stop_hermes; _stop_laguna; _stop_nemotron   # box rule: only the personas model stays
    _stop_markets_model                                        # markets' GPU model must go...
    systemctl --user stop markets-webui.service >/dev/null 2>&1 || true   # ...and its UI (it points at :8504)
    pkill -f "uvicorn server:app" 2>/dev/null || true          # agent-stack GUI :8600 (keep :8505)
    docker start agentmem-pg >/dev/null 2>&1 || true           # memory MCP backend (optional)
    # Gate unless the personas model (:8505) is already the tenant — agentic runs ON it.
    docker ps --format '{{.Names}}' | grep -qx qwen8b-personas || _wait_gpu_clear
    sleep 2
    ( bash "$HOME/gb10-agentic/scripts/serve.sh" >"$HOME/gb10-agentic/logs/serve.log" 2>&1 & )  # ensure :8505 (cold ~2-3 min)
    bash "$HOME/gb10-agentic/webui/launch.sh"  >/dev/null 2>&1 || true                          # workforce GUI :8610
    # The A2A hop's other end: markets' CPU-only data services + the markets-analyst agent (:8624).
    # No GPU, so they coexist with the personas model and the one-model rule is untouched.
    docker start nemomem-pg >/dev/null 2>&1 || true
    systemctl --user start marketd.service newsd.service markets-a2a.service >/dev/null 2>&1 || true
    echo "→ switching to gb10-agentic (workforce GUI :8610; personas :8505 load ~2-3 min if cold;" \
         "markets-analyst A2A agent :8624 up for the Analyst node)" ;;

  hermes|qwen|qwen-hermes)
    _stop_all_except hermes; _wait_gpu_clear
    # Ensure the vLLM backend (:8503) exists and is up before the scheduler starts, so cron jobs
    # never fire into a dead backend. `docker start` fails (non-zero) when the container is absent —
    # in that case (re)create it via serve_qwen.sh (which runs the mem_guard pre-flight + docker run).
    if ! docker start qwen-vllm >/dev/null 2>&1; then
      bash "$HERMES/scripts/serve_qwen.sh" >/dev/null 2>&1 || true
    fi
    # Wait (bounded, ~3 min) for the container to bind :8503 before starting the dashboard/scheduler.
    for _ in $(seq 1 90); do _up 8503 && break; sleep 2; done
    systemctl --user start qwen-hermes-dashboard.service >/dev/null 2>&1 || true  # UI :8502
    echo "→ switching to qwen-hermes (dashboard :8502 + vLLM :8503, ~1-3 min to load weights)" ;;

  nemotron|sovereign)
    # gb10-nemotron: vLLM (:8005 raw / gateway :8001) + memd + netgate + web UI :8090.
    # Support containers no longer carry restart:unless-stopped (cleared 2026-09-01), so they
    # must be started explicitly rather than relied upon to already be up.
    _stop_all_except nemotron; _wait_gpu_clear
    docker start nemomem-pg netgate-searxng >/dev/null 2>&1 || true
    systemctl --user start nemotron-vllm.service >/dev/null 2>&1 || true
    # Gateway/UI/memd only make sense once vLLM answers; vLLM binds long before it can serve.
    for _ in $(seq 1 300); do _up 8005 && break; sleep 2; done
    systemctl --user start nemotron-gateway.service netgate.service \
                          nemomem-memd.service gb10nem-webui.service >/dev/null 2>&1 || true
    echo "→ switching to gb10-nemotron (web UI :8090, gateway :8001; ~4 min to load weights)" ;;

  laguna|poolside)
    # Laguna S-2.1 NVFP4 is ~71 GiB of weights — a SOLE-TENANT workload on this 128 GB box.
    # Everything else must be down before it starts, or the box OOMs into swap.
    _stop_all_except laguna; _wait_gpu_clear
    systemctl --user start laguna-vllm.service >/dev/null 2>&1 || true
    # The UI starts immediately and shows a red status dot until the model answers, which is
    # friendlier than a connection-refused page during the long load.
    systemctl --user start laguna-webui.service >/dev/null 2>&1 || true
    # Cold start is ~14 min MEASURED (93 GiB of weights to page in), not the 10 min the published
    # guides suggest — they assume a 71 GB checkpoint. Wait up to 16 min.
    for _ in $(seq 1 480); do _up 8003 && break; sleep 2; done
    echo "→ switching to poolside Laguna S-2.1 (chat UI :8091, API :8003; ~14 min to load weights)" ;;

  markets|trading|market-desk)
    # gb10-markets: Qwen3.6-35B-A3B-FP8 (~48-55 GB = half the box) + marketd + Market Desk UI.
    _stop_all_except markets
    # Gate only when markets is NOT already the GPU tenant: re-running `markets` while it is up would
    # otherwise wait 180 s on its own vLLM and print a false "GPU still busy — may OOM" (found in P6).
    systemctl --user is-active --quiet markets-vllm.service || _wait_gpu_clear
    # web_search/web_fetch go through nemotron's netgate + SearXNG; _stop_nemotron just stopped them.
    docker start netgate-searxng >/dev/null 2>&1 || true
    # Long-term memory: memd instance (nemotron's code) on :8622, db `marketsmem` in nemomem-pg.
    docker start nemomem-pg >/dev/null 2>&1 || true
    systemctl --user start netgate.service marketd.service markets-memd.service newsd.service \
        markets-a2a.service >/dev/null 2>&1 || true   # newsd :8623 = news/sentiment, markets-a2a :8624 = A2A agent (both CPU)
    # reset-failed first: StartLimitBurst=3/h counts EVERY start, so a 4th deliberate switch within an
    # hour would silently hit start-limit-hit. The limit still guards against crash loops (Restart=).
    systemctl --user reset-failed markets-vllm.service >/dev/null 2>&1 || true
    systemctl --user start markets-vllm.service >/dev/null 2>&1 || true
    # UI first so the page answers (red model dot) during the ~6 min cold load.
    systemctl --user start markets-webui.service >/dev/null 2>&1 || true
    for _ in $(seq 1 360); do curl -sf -m 2 http://127.0.0.1:8504/v1/models >/dev/null 2>&1 && break; sleep 2; done
    # Write any daily brief that went "pending" because the model was down at 16:40 ET.
    ( cd "$HOME/gb10-markets" && setsid .venv/bin/python -m marketd brief --pending \
        >>"$HOME/gb10-markets/logs/brief-catchup.log" 2>&1 </dev/null & )
    echo "→ switching to gb10-markets (Market Desk :8620, model :8504; ~6 min cold load)" ;;

  down|idle|stop)
    _stop_all_except ""
    echo "→ all stopped — GPU idle" ;;

  status|"")
    _up 8501 && echo "gb10-demo        UP    :8501" || echo "gb10-demo        down"
    _up 8600 && echo "agent-stack GUI  UP    :8600" || echo "agent-stack GUI  down"
    _up 8505 && echo "agent personas   UP    :8505" || echo "agent personas   down"
    _up 8610 && echo "agentic GUI      UP    :8610" || echo "agentic GUI      down"
    _up 8502 && echo "hermes dashboard UP    :8502" || echo "hermes dashboard down"
    _up 8503 && echo "hermes vLLM      UP    :8503" || echo "hermes vLLM      down"
    _up 8090 && echo "nemotron web UI  UP    :8090" || echo "nemotron web UI  down"
    _up 8001 && echo "nemotron gateway UP    :8001" || echo "nemotron gateway down"
    _up 8091 && echo "laguna chat UI   UP    :8091" || echo "laguna chat UI   down"
    # HTTP on 127.0.0.1, not a port check: netgate (nemotron/markets web filter) listens on
    # 172.19.0.1:8003, and a bare port check reported Laguna "UP" whenever netgate ran.
    curl -s -m 2 -o /dev/null http://127.0.0.1:8003/health && echo "laguna vLLM      UP    :8003" || echo "laguna vLLM      down"
    _up 8620 && echo "markets UI       UP    :8620" || echo "markets UI       down"
    _up 8504 && echo "markets vLLM     UP    :8504" || echo "markets vLLM     down"
    _up 8621 && echo "marketd          UP    :8621" || echo "marketd          down"
    _up 8622 && echo "markets memory   UP    :8622" || echo "markets memory   down"
    _up 8623 && echo "markets news     UP    :8623" || echo "markets news     down"
    _up 8624 && echo "markets A2A      UP    :8624" || echo "markets A2A      down"
    _up 8000 && echo "switch launcher  UP    :8000" || echo "switch launcher  down" ;;

  *) echo "usage: proj-switch.sh {demo|agent|agentic|hermes|nemotron|laguna|markets|status|down}"; exit 1 ;;
esac
