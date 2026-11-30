#!/usr/bin/env bash
# Start the project ticked as "start automatically on reboot" on the switcher page.
#
# The web page only RECORDS the choice (gb10-switch/default.json); this script is what acts on it,
# once, at boot, driven by gb10-default.service. Kept separate from the launcher so that restarting
# the web UI never re-triggers a switch.
#
# Doing nothing when no default is set is the correct behaviour: it leaves the GPU idle, which is
# what you want after the 2026-08-25 incident where two stacks auto-started and collided.
set -uo pipefail

STATE="$HOME/gb10-switch/default.json"
SWITCH="$HOME/proj-switch.sh"

[ -r "$STATE" ] || { echo "no default set (no $STATE) — leaving GPU idle"; exit 0; }

ID=$(python3 -c '
import json,sys
try:
    d=json.load(open(sys.argv[1])).get("default")
    print(d if isinstance(d,str) else "")
except Exception:
    print("")
' "$STATE" 2>/dev/null)

[ -n "$ID" ] || { echo "no default set — leaving GPU idle"; exit 0; }

echo "boot default = $ID — switching"
# proj-switch.sh stops every OTHER project and waits for the GPU to be clear before starting this
# one, so this is safe even if something survived the reboot or was started by hand first.
exec bash "$SWITCH" "$ID"
