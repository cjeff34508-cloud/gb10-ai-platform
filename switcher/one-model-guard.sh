#!/usr/bin/env bash
# one-model-guard.sh <name> — THE BOX RULE: only one model may be loaded on the GB10 at a time.
#
# Called immediately before every model launch on this box (the ExecStartPre of each model unit,
# and right before `docker run` / `docker start` in every serve script). It refuses to launch while
# ANY other process holds the GPU, so a model started by hand, by a stray script, or by a health
# timer can never stack on top of the running one. The supported way to change models is
# `~/proj-switch.sh <project>` (or the :8000 page), which stops the others first.
#
# Waits up to ONE_MODEL_GUARD_WAIT seconds (default 60) for memory to be released before refusing:
# a legitimate handoff or `systemctl restart` frees the previous engine within a few seconds, but
# the stop command returns before the GPU is actually free.
#
# Emergency bypass (you know what you are doing): ONE_MODEL_GUARD=off
set -uo pipefail
name=${1:-model}
[ "${ONE_MODEL_GUARD:-on}" = off ] && { echo "one-model-guard: BYPASSED for $name (ONE_MODEL_GUARD=off)" >&2; exit 0; }
wait=${ONE_MODEL_GUARD_WAIT:-60}

busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . ; }

for _ in $(seq 1 $(( (wait + 1) / 2 ))); do
  [ "$(busy)" -eq 0 ] && exit 0
  sleep 2
done
[ "$(busy)" -eq 0 ] && exit 0

{
  echo "one-model-guard: REFUSING to start '$name' — another model already holds the GPU (box rule: one model at a time)."
  echo "  GPU processes:"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/    /'
  echo "  Running containers: $(docker ps --format '{{.Names}}' 2>/dev/null | tr '\n' ' ')"
  echo "  To change models use:  ~/proj-switch.sh <demo|agent|agentic|hermes|nemotron|laguna|markets|down>"
} >&2
exit 75   # 1-254 => systemd ExecCondition skips the unit (no failure, no restart); scripts check non-zero
