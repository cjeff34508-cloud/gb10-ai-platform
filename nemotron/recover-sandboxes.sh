#!/usr/bin/env bash
# Bring the OpenShell gateway and each sandbox's dashboard port-forward back after a reboot.
#
# WHY THIS EXISTS (verified by an actual reboot on 2026-08-13):
# The sandbox *containers* come back on their own — they carry `restart: unless-stopped`.
# The OpenShell **gateway** does not. It is a host process on 127.0.0.1:8080 with no unit
# of its own, so after a reboot `nemoclaw`/`nemohermes` fail with "tcp connect error /
# Connection refused" even though every container looks healthy. The port-forward that
# serves each sandbox dashboard is gone too.
#
# `<cli> <sandbox> recover` restarts both. This script just runs it for every registered
# sandbox that belongs to this project.
#
# Deliberately does NOT touch `gb10-legal` — that sandbox belongs to ~/gb10-agent-stack.
set -uo pipefail

export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
LOG="$HOME/gb10-nemotron/logs/recover.log"
mkdir -p "$(dirname "$LOG")"

log() { printf '%s %s\n' "$(date -Is)" "$*" >> "$LOG"; }

log "recover: starting"

# Docker must be up before any of this can work.
for _ in $(seq 1 60); do
    docker info >/dev/null 2>&1 && break
    sleep 5
done
if ! docker info >/dev/null 2>&1; then
    log "recover: docker never became ready — giving up"
    exit 0   # never fail the boot
fi

# name:cli pairs — a Hermes sandbox must be recovered with nemohermes.
for entry in "main-assistant:nemoclaw" "hermes-agent:nemohermes"; do
    name="${entry%%:*}"
    cli="${entry##*:}"

    if ! grep -q "\"$name\"" "$HOME/.nemoclaw/sandboxes.json" 2>/dev/null; then
        log "recover: $name not registered, skipping"
        continue
    fi

    log "recover: $name via $cli"
    if timeout 900 "$cli" "$name" recover >>"$LOG" 2>&1; then
        log "recover: $name ok"
    else
        log "recover: $name FAILED (exit $?)"
    fi
done

if ss -tln 2>/dev/null | grep -q '127.0.0.1:8080'; then
    log "recover: gateway listening on 127.0.0.1:8080 — done"
else
    log "recover: WARNING gateway is still not listening on 8080"
fi

exit 0
