#!/usr/bin/env bash
# Phase 3 verification for the Laguna S-2.1 server.
#
# The point of this script is the TOOL-CALL probe. Poolside's own guidance and every community
# recipe warn that a mismatched vLLM/parser stack does not error — it silently returns prose where
# tool_calls should be, or outright token salad. A server that answers /v1/models tells you nothing.
# Both wire formats are checked because Cline uses the OpenAI one and Claude Code uses the
# Anthropic one, and they go through different serving paths in vLLM.
set -uo pipefail

PORT=8003
KEY="$(grep '^VLLM_API_KEY=' "${LAGUNA_ENV:-$HOME/gb10-laguna/etc/vllm.env}" | cut -d= -f2-)"
# NOTE: vLLM authenticates with Authorization: Bearer ONLY. Anthropic's native x-api-key header
# is rejected with 401 even on /v1/messages, so Claude Code must use ANTHROPIC_AUTH_TOKEN
# (which sends Bearer), NOT ANTHROPIC_API_KEY (which sends x-api-key).
B="http://localhost:$PORT"
H_AUTH="Authorization: Bearer $KEY"
H_JSON="Content-Type: application/json"
TALLY=$(mktemp)   # counters must survive the pipeline subshells below
ok(){ echo "  PASS  $1"; echo p >> "$TALLY"; }
no(){ echo "  FAIL  $1"; echo f >> "$TALLY"; }

TOOLS='[{"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}}}]'

echo "== 1. /v1/models =="
M=$(curl -sf -m 15 -H "$H_AUTH" "$B/v1/models")
echo "$M" | grep -q 'laguna-s-2.1' && ok "serves laguna-s-2.1" || { no "model id missing"; echo "$M" | head -c 300; }

echo "== 2. OpenAI chat completion (plain) =="
R=$(curl -sf -m 120 -H "$H_AUTH" -H "$H_JSON" "$B/v1/chat/completions" -d '{
  "model":"laguna-s-2.1","max_tokens":64,
  "messages":[{"role":"user","content":"Reply with exactly the word: ready"}]}')
C=$(echo "$R" | python3 -c 'import json,sys;print((json.load(sys.stdin)["choices"][0]["message"].get("content") or "")[:120])' 2>/dev/null)
[ -n "$C" ] && ok "content returned: ${C:0:60}" || { no "no content"; echo "$R" | head -c 300; }

echo "== 3. OpenAI TOOL CALL (the load-bearing check) =="
R=$(curl -sf -m 120 -H "$H_AUTH" -H "$H_JSON" "$B/v1/chat/completions" -d "{
  \"model\":\"laguna-s-2.1\",\"max_tokens\":256,\"tools\":$TOOLS,\"tool_choice\":\"auto\",
  \"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Paris? Use the tool.\"}]}")
echo "$R" | python3 -c '
import json,sys
m=json.load(sys.stdin)["choices"][0]["message"]
tc=m.get("tool_calls") or []
if tc:
    f=tc[0]["function"]; print("TOOLCALL_OK", f["name"], f["arguments"][:120])
else:
    print("TOOLCALL_MISSING content=", (m.get("content") or "")[:200])
' 2>/dev/null | { read -r line; case "$line" in
    TOOLCALL_OK*) ok "structured tool_calls -> ${line#TOOLCALL_OK }";;
    *) no "NO tool_calls (this is the silent-failure mode) -> $line";;
  esac; }

echo "== 4. Anthropic /v1/messages (what Claude Code uses) =="
R=$(curl -sf -m 120 -H "$H_AUTH" -H "anthropic-version: 2023-06-01" -H "$H_JSON" "$B/v1/messages" -d '{
  "model":"laguna-s-2.1","max_tokens":64,
  "messages":[{"role":"user","content":"Reply with exactly the word: ready"}]}')
T=$(echo "$R" | python3 -c '
import json,sys
d=json.load(sys.stdin)
print("".join(b.get("text","") for b in d.get("content",[]) if b.get("type")=="text")[:120])' 2>/dev/null)
[ -n "$T" ] && ok "anthropic router responds: ${T:0:60}" || { no "anthropic /v1/messages failed"; echo "$R" | head -c 300; }

echo "== 5. Anthropic tool_use block =="
R=$(curl -sf -m 120 -H "$H_AUTH" -H "anthropic-version: 2023-06-01" -H "$H_JSON" "$B/v1/messages" -d '{
  "model":"laguna-s-2.1","max_tokens":256,
  "tools":[{"name":"get_weather","description":"Get the current weather for a city","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],
  "messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}]}')
echo "$R" | python3 -c '
import json,sys
d=json.load(sys.stdin)
tu=[b for b in d.get("content",[]) if b.get("type")=="tool_use"]
print("TU_OK "+tu[0]["name"]+" "+json.dumps(tu[0].get("input"))[:120] if tu else "TU_MISSING stop="+str(d.get("stop_reason")))
' 2>/dev/null | { read -r line; case "$line" in
    TU_OK*) ok "anthropic tool_use -> ${line#TU_OK }";;
    *) no "no tool_use block -> $line";;
  esac; }

echo
echo "== memory =="; free -g | sed -n 2p
echo "== swap (must stay 0) =="; free -g | sed -n 3p
echo
pass=$(grep -c p "$TALLY"); fail=$(grep -c f "$TALLY"); rm -f "$TALLY"
echo "RESULT: $pass passed, $fail failed"
[ "$fail" -eq 0 ] || exit 1
