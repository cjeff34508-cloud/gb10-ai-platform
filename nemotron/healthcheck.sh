#!/usr/bin/env bash
# Health check for the Nemotron stack. Logs one line per run; exits non-zero if
# anything essential is down, so a timer/cron can alert on it.
#
#   ~/gb10-nemotron/bin/healthcheck.sh            # human-readable
#   ~/gb10-nemotron/bin/healthcheck.sh --quiet    # log line only, for the timer
set -uo pipefail

ROOT="${ROOT:-$HOME/gb10-nemotron}"
LOG="$ROOT/logs/health.log"
QUIET=0
[ "${1:-}" = "--quiet" ] && QUIET=1

mkdir -p "$ROOT/logs"
fail=0
notes=()

say() { [ "$QUIET" -eq 1 ] || echo "$@"; }

# --- the model, through the gateway (the path clients actually use) ---
code=$(curl -s -o /dev/null -m 15 -w '%{http_code}' http://127.0.0.1:8001/v1/models 2>/dev/null)
if [ "$code" = "200" ]; then
  say "  OK    gateway :8001  /v1/models 200"
else
  say "  FAIL  gateway :8001  got '${code:-no response}'"
  notes+=("gateway=$code"); fail=1
fi

# --- vLLM itself, so a gateway-only failure is distinguishable from a model failure ---
code=$(curl -s -o /dev/null -m 15 -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null)
if [ "$code" = "200" ]; then
  say "  OK    vllm    :8000  /health 200"
else
  say "  FAIL  vllm    :8000  got '${code:-no response}'"
  notes+=("vllm=$code"); fail=1
fi

# --- web UI ---
code=$(curl -s -o /dev/null -m 15 -w '%{http_code}' http://127.0.0.1:8090/ 2>/dev/null)
if [ "$code" = "200" ]; then
  say "  OK    webui   :8090  200"
else
  say "  FAIL  webui   :8090  got '${code:-no response}'"
  notes+=("webui=$code"); fail=1
fi

# --- memory service (:8002) and its pgvector store ---
# Non-fatal on purpose: with memd down, chat still works, it just forgets. Flagging it
# as FAIL would make the whole stack look broken over a degraded extra.
mem_json=$(curl -s -m 10 http://127.0.0.1:8002/health 2>/dev/null)
if printf '%s' "$mem_json" | grep -q '"ok":true'; then
  counts=$(printf '%s' "$mem_json" | sed -n 's/.*"counts":{\([^}]*\)}.*/\1/p')
  say "  OK    memd    :8002  $counts"
else
  say "  WARN  memd    :8002  down — chat works, memory and uploads do not"
  notes+=("memd=down")
fi

if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx nemomem-pg; then
  say "  OK    pgvector      nemomem-pg up"
else
  say "  WARN  pgvector      nemomem-pg not running"
  notes+=("nemomem-pg=down")
fi

# --- netgate, the agents' filtered route to the internet ---
# Non-fatal: with netgate down the agents lose web access, which is a degraded agent,
# not a broken box. It is bound to the docker bridge, so probe that address, not
# localhost — a localhost probe would pass while the sandbox still could not reach it.
if curl -s -m 10 http://172.19.0.1:8003/health 2>/dev/null | grep -q '"ok":true'; then
  ng=$(curl -s -m 10 http://172.19.0.1:8003/health | sed -n 's/.*"stats":{\(.*\)}}/\1/p')
  say "  OK    netgate :8003  $ng"
else
  say "  WARN  netgate :8003  down — agents have no internet"
  notes+=("netgate=down")
fi

# --- searxng, the search backend behind netgate ---
# Non-fatal: netgate falls back to scraping DuckDuckGo and Mojeek without it, which works
# until an agent's query burst gets rate-limited.
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx netgate-searxng; then
  say "  OK    searxng :8004  up"
else
  say "  WARN  searxng :8004  down — search falls back to scrapers, expect rate limits"
  notes+=("searxng=down")
fi

# --- memory against the 110 GiB budget ---
read -r total avail <<<"$(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{print t, a}' /proc/meminfo)"
used_gib=$(awk -v t="$total" -v a="$avail" 'BEGIN{printf "%.1f", (t-a)/1048576}')
over=$(awk -v u="$used_gib" 'BEGIN{print (u>110)?1:0}')
if [ "$over" -eq 1 ]; then
  say "  WARN  memory  ${used_gib} GiB — OVER the 110 GiB budget"
  notes+=("mem=${used_gib}GiB"); fail=1
else
  say "  OK    memory  ${used_gib} GiB of 110 GiB budget"
fi

# --- swap: this box swapping means the budget was blown, even if used<110 ---
swap_mib=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{printf "%d", (t-f)/1024}' /proc/meminfo)
if [ "$swap_mib" -gt 2048 ]; then
  say "  WARN  swap    ${swap_mib} MiB in use — memory pressure"
  notes+=("swap=${swap_mib}MiB")
fi

status=$([ "$fail" -eq 0 ] && echo OK || echo FAIL)
printf '%s %s mem=%sGiB swap=%sMiB %s\n' \
  "$(date -Is)" "$status" "$used_gib" "$swap_mib" "${notes[*]:-}" >> "$LOG"

[ "$QUIET" -eq 1 ] || echo "  -> $status (logged to $LOG)"
exit "$fail"
