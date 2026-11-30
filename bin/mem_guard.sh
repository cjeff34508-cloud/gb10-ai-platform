#!/usr/bin/env bash
# Pre-flight unified-memory guard for the Dell Pro Max GB10.
# The Dell Pro Max GB10 has ONE 128 GB pool shared by CPU+GPU (GPU memory == system RAM). If a
# vLLM server reserves too much and the rest of the system then needs pages, the
# NVIDIA allocator can DEADLOCK the kernel (hung task -> box unresponsive, 2026-06-30).
# This refuses to launch a heavy GPU workload unless enough memory is currently free.
#
# Usage:  bash mem_guard.sh   (exit 1 if insufficient)   env: MIN_FREE_GB (default 40)
MIN_FREE_GB="${MIN_FREE_GB:-40}"
avail=$(free -g | awk '/^Mem:/{print $7}')
if [ "${avail:-0}" -lt "$MIN_FREE_GB" ]; then
  echo "MEM-GUARD: only ${avail}G available (< ${MIN_FREE_GB}G required) — refusing to launch." >&2
  echo "  A heavy GPU job is probably already running. Free it first:" >&2
  echo "    docker ps   # then: docker stop qwen-vllm | qwen8b-personas" >&2
  exit 1
fi
echo "MEM-GUARD ok: ${avail}G available (>= ${MIN_FREE_GB}G)."
