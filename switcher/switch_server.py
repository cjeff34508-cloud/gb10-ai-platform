#!/usr/bin/env python3
"""GB10 project switcher — a tiny always-on web launcher that flips the box between
gb10-demo, the gb10-agent-stack and qwen-hermes. Pure stdlib (no uvicorn/fastapi) so
it never collides with the projects' own servers and has zero deps. Calls
~/proj-switch.sh.

Projects live in the PROJECTS registry below — the status API, the cards and the
client-side JS all render from it, so a new project is one more entry (plus a branch
in proj-switch.sh).

Runs on :8000 (LAN). Kept alive by the gb10-switch systemd user service.
"""
import json
import os
import socket
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
SWITCH = os.path.join(HOME, "proj-switch.sh")
PORT = int(os.environ.get("PORT", "8000"))

# Decorative hero images shown at the bottom of the page. `old_tech` loads first
# (the default); clicking the image cross-fades to `gemini`, and back. Read once
# at startup and served from memory; guarded so a missing file never stops the
# switcher from booting.
def _load_img(fname: str) -> bytes:
    try:
        with open(os.path.join(HERE, fname), "rb") as f:
            return f.read()
    except Exception:
        return b""

GEMINI_PNG = _load_img("gemini.png")
OLD_TECH_PNG = _load_img("old_tech.png")

# How long a switch may stay "starting…" before we give up on the spinner.
# A cold vLLM start can run several minutes; Laguna S-2.1 is ~71 GiB of NVFP4 weights and takes
# ~10 min, which overran the previous 420 s cap and made the card give up while it was still loading.
SWITCH_TIMEOUT = 840

# Which project (if any) should be started automatically at boot. One GPU means one default, so
# this holds a single id or null — the checkboxes on the page are mutually exclusive for that
# reason. Read and written here; ACTED ON at boot by gb10-default.service via apply-default.sh.
DEFAULT_FILE = os.path.join(HERE, "default.json")


def get_default():
    try:
        with open(DEFAULT_FILE) as f:
            d = json.load(f).get("default")
        return d if d in IDS else None
    except Exception:
        return None


def set_default(pid):
    pid = pid if pid in IDS else None
    tmp = DEFAULT_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"default": pid}, f)
    os.replace(tmp, DEFAULT_FILE)   # atomic, so a crash mid-write cannot leave a truncated file
    return pid

# Project registry. Each entry:
#   id      — matches the proj-switch.sh subcommand
#   name    — card heading
#   role    — card subheading (may contain HTML entities)
#   link    — port the "open" link points at
#   ready   — probes that must ALL pass for the project to count as up/active
#   extra   — named sub-service probes; shown as a suffix on the card and also
#             required before the switch is considered finished
# Probe specs: ("tcp", port) or ("http", port, path).
PROJECTS = [
    {"id": "demo", "name": "gb10-demo", "role": "Benchmark &amp; TCO suite &middot; :8501",
     "link": 8501, "ready": [("tcp", 8501)], "extra": []},
    {"id": "agent", "name": "agent-stack", "role": "On-box AI demos &middot; GUI :8600 &middot; personas :8505",
     "link": 8600, "ready": [("tcp", 8600)], "extra": [["personas", ("tcp", 8505)]]},
    # gb10-agentic runs ON the agent-stack's personas (:8505); its own process is the
    # workforce GUI on :8610, which is what "ready" keys on (unique to this project).
    {"id": "agentic", "name": "gb10-agentic", "role": "AI Workforce demo &middot; GUI :8610 &middot; personas :8505",
     "link": 8610, "ready": [("tcp", 8610)], "extra": [["personas", ("tcp", 8505)]]},
    # ready keys on :8502 (unique to this project), NOT :8503 — the agent-stack's
    # coder mode binds 8503 too. The model probe is HTTP because vLLM listens on
    # 8503 minutes before it can actually serve. :8502 is basic-auth'd (401), so
    # it stays a TCP check.
    {"id": "hermes", "name": "qwen-hermes", "role": "Qwen3.8-27B &amp; Hermes agent &middot; UI :8502 &middot; vLLM :8503",
     "link": 8502, "ready": [("tcp", 8502)], "extra": [["model", ("http", 8503, "/v1/models")]]},
    # ready keys on the web UI (:8090). The model probe goes through the GATEWAY (:8001), never the
    # raw vLLM port — the gateway is what repairs the intermittent null-content responses, and the
    # raw port moved to :8005 on 2026-09-01 so this launcher could own :8000 permanently.
    {"id": "nemotron", "name": "gb10-nemotron", "role": "Sovereign AI Assistant &middot; UI :8090 &middot; gateway :8001",
     "link": 8090, "ready": [("tcp", 8090)], "extra": [["model", ("http", 8001, "/v1/models")]]},
    # Laguna has no web UI of its own — it is an API endpoint that VS Code talks to (Claude Code via
    # /v1/messages, Cline via /v1). The model probe uses /health, NOT /v1/models: the server runs
    # with --api-key, so /v1/models answers 401 and would never read as ready.
    # link is the CHAT UI on :8091, never the vLLM port — browsing :8003 gets vLLM's bare 404, or a
    # 401 on /v1/*, since a browser cannot send the Authorization: Bearer header it requires.
    # ready keys on the UI; the model probe uses vLLM's unauthenticated /health.
    {"id": "laguna", "name": "gb10-laguna", "role": "Poolside Laguna S-2.1 118B &middot; UI :8091 &middot; API :8003",
     "link": 8091, "ready": [("tcp", 8091)], "extra": [["model", ("http", 8003, "/health")]]},
    # gb10-markets (2026-09-21): ready keys on the Market Desk UI (:8620, unique to this project).
    # vLLM is localhost-only with no API key, so /v1/models is a clean 200 once it can serve; marketd
    # (:8621) is the market-data service the chat's tools call.
    {"id": "markets", "name": "gb10-markets", "role": "Market Desk &middot; Qwen3.6-35B-A3B reasoning &middot; UI :8620",
     "link": 8620, "ready": [("tcp", 8620)],
     "extra": [["model", ("http", 8504, "/v1/models")], ["data", ("http", 8621, "/health")]]},
]
IDS = [p["id"] for p in PROJECTS]

# switching state: {"target": <project id>|None, "since": ts}
_state = {"target": None, "since": 0.0}
_lock = threading.Lock()


def port_up(p: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.3)
    try:
        s.connect(("127.0.0.1", p)); return True
    except Exception:
        return False
    finally:
        s.close()


def http_ok(port: int, path: str) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=1.0) as r:
            return r.status == 200
    except Exception:
        return False


def probe(spec) -> bool:
    kind = spec[0]
    if kind == "tcp":
        return port_up(spec[1])
    if kind == "http":
        return http_ok(spec[1], spec[2])
    return False


def status() -> dict:
    projects = {}
    for p in PROJECTS:
        projects[p["id"]] = {
            "up": all(probe(s) for s in p["ready"]),
            "extra": {name: probe(s) for name, s in p["extra"]},
        }
    active = next((i for i in IDS if projects[i]["up"]), None)
    with _lock:
        target, since = _state["target"], _state["since"]
        # clear the switching flag once the target is fully up (or after a timeout)
        if target:
            t = projects.get(target, {})
            done = t.get("up") and all(t.get("extra", {}).values())
            if done or (time.time() - since > SWITCH_TIMEOUT):
                _state["target"] = None
                target = None
    return {"projects": projects, "active": active, "switching": target,
            "default": get_default()}


def do_switch(target: str):
    with _lock:
        _state["target"] = target if target in IDS else None
        _state["since"] = time.time()
    subprocess.Popen(["bash", SWITCH, target],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


CARD = """  <div class=card id=c-{id}>
    <div><span class="dot" id=d-{id}></span><span class=nm>{name}</span></div>
    <div class=role>{role}</div>
    <div class=state id=s-{id}>&nbsp;</div>
    <button id=b-{id} onclick="go('{id}')">Start {name}</button>
    <label class=defbox><input type=checkbox id=k-{id} onchange="setDefault('{id}',this.checked)">
      <span>Start automatically on reboot</span></label>
  </div>"""

PAGE = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>GB10 Project Switcher</title><style>
:root{{--bg:#071620;--card:#0e2432;--line:#1c4055;--ink:#e9eff3;--muted:#93a8b6;
  --blue:#00a9e0;--good:#3ddc84;--warn:#f5b301}}
*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;background:linear-gradient(160deg,#061219,#0b1f2a);
  color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  display:flex;flex-direction:column;align-items:center;padding:40px 18px}}
h1{{font-size:20px;letter-spacing:.3px;margin:0 0 4px}}.sub{{color:var(--muted);font-size:13px;margin-bottom:26px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;width:100%;max-width:1100px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;
  display:flex;flex-direction:column;gap:12px}}
.card.active{{border-color:var(--good);box-shadow:0 0 0 1px var(--good)}}
.nm{{font-size:16px;font-weight:700}}.role{{color:var(--muted);font-size:12.5px}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;background:#3a4d5a;margin-right:7px}}
.dot.up{{background:var(--good);box-shadow:0 0 8px var(--good)}}.dot.sw{{background:var(--warn);box-shadow:0 0 8px var(--warn)}}
.state{{font-size:12.5px;color:var(--muted)}}
button{{font-family:inherit;font-weight:600;font-size:14px;border:none;border-radius:10px;padding:12px;
  cursor:pointer;background:var(--blue);color:#03222e}}button:hover{{filter:brightness(1.08)}}
button:disabled{{opacity:.4;cursor:not-allowed}}
.foot{{margin-top:22px;color:var(--muted);font-size:12px;text-align:center}}
.spin{{width:13px;height:13px;border:2.5px solid var(--line);border-top-color:var(--warn);border-radius:50%;
  display:inline-block;vertical-align:-2px;animation:s .8s linear infinite}}@keyframes s{{to{{transform:rotate(360deg)}}}}
.downbtn{{margin-top:18px;background:transparent;color:var(--muted);border:1px solid var(--line)}}
code{{background:#03121a;padding:2px 7px;border-radius:6px;color:var(--blue)}}
.defbox{{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted);cursor:pointer;
  border-top:1px solid var(--line);padding-top:10px;margin-top:2px;user-select:none}}
.defbox input{{accent-color:var(--blue);width:15px;height:15px;cursor:pointer;flex:none}}
.defbox.on{{color:var(--good)}}
.hero{{width:100%;max-width:1100px;height:auto;margin-top:34px;border-radius:16px;
  border:1px solid var(--line);display:block;cursor:pointer;transition:opacity .5s ease}}
</style></head><body>
<h1>GB10 Project Switcher</h1>
<div class=sub>One GPU, one project at a time &middot; the switch takes a moment to load models<br>
Ticking &ldquo;start automatically on reboot&rdquo; unticks the others &mdash; only one project can own the GPU</div>
<div class=grid>
{cards}
</div>
<button class=downbtn onclick="go('down')">Stop all (idle the GPU)</button>
<div class=foot>Shell equivalent: <code>proj-switch.sh {ids}|status|down</code></div>
<img class=hero id=hero src="/old_tech.png" alt="GB10" title="Click to reveal">
<script>
const PROJECTS = {registry};
async function go(t){{
  document.querySelectorAll('button').forEach(b=>b.disabled=true);
  await fetch('/api/switch',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{to:t}})}});
  setTimeout(tick,800);
}}
function link(port){{return 'http://'+location.hostname+':'+port;}}
// Exclusive by construction: sending an id replaces whatever was set, and unticking sends null.
// The server is the single source of truth — we re-render from the next /api/status either way.
async function setDefault(id, on){{
  try{{
    await fetch('/api/default',{{method:'POST',headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{id: on ? id : null}})}});
  }}catch(e){{}}
  tick();
}}
async function tick(){{
  let s; try{{ s=await (await fetch('/api/status')).json(); }}catch(e){{ return; }}
  for(const p of PROJECTS){{
    const who=p.id, ps=s.projects[who]||{{up:false,extra:{{}}}}, up=ps.up;
    const dot=document.getElementById('d-'+who), st=document.getElementById('s-'+who),
          card=document.getElementById('c-'+who), btn=document.getElementById('b-'+who);
    const sw=(s.switching===who);
    // sub-services: " · model ready" / " · model loading…"
    const extra=Object.entries(ps.extra||{{}}).map(([k,v])=>' &middot; '+k+(v?' ready':' loading…')).join('');
    dot.className='dot'+(up?' up':(sw?' sw':''));
    card.classList.toggle('active', s.active===who && !s.switching);
    if(sw){{ st.innerHTML='<span class=spin></span> starting…'+(up?extra:''); }}
    else if(up){{ st.innerHTML = p.link
        ? 'running &rarr; <a href="'+link(p.link)+'" style="color:var(--blue)">open</a>'+extra
        : 'running &middot; API only, no web UI'+extra; }}
    else{{ st.textContent='stopped'; }}
    btn.disabled = sw || (s.active===who && !s.switching);
    const box=document.getElementById('k-'+who);
    if(box){{ box.checked = (s.default===who); box.parentElement.classList.toggle('on', s.default===who); }}
  }}
}}
tick(); setInterval(tick, 3000);
// Hero image: starts on old_tech, click cross-fades to the new image (and back).
const hero=document.getElementById('hero');
let heroNew=false;
hero.addEventListener('click',()=>{{
  heroNew=!heroNew;
  hero.style.opacity='0';
  setTimeout(()=>{{ hero.src=heroNew?'/gemini.png':'/old_tech.png'; }},500);
}});
hero.addEventListener('load',()=>{{ hero.style.opacity='1'; }});
</script></body></html>""".format(
    cards="\n".join(CARD.format(**p) for p in PROJECTS),
    ids="|".join(IDS),
    registry=json.dumps([{"id": p["id"], "link": p["link"]} for p in PROJECTS]),
)


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/api/status"):
            self._send(200, json.dumps(status()))
        elif self.path.startswith("/api/default"):
            self._send(200, json.dumps({"default": get_default()}))
        elif self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/gemini.png":
            if GEMINI_PNG:
                self._send(200, GEMINI_PNG, "image/png")
            else:
                self._send(404, json.dumps({"error": "not found"}))
        elif self.path == "/old_tech.png":
            if OLD_TECH_PNG:
                self._send(200, OLD_TECH_PNG, "image/png")
            else:
                self._send(404, json.dumps({"error": "not found"}))
        elif self.path == "/healthz":
            self._send(200, "ok", "text/plain")
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path.startswith("/api/switch"):
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            to = str(body.get("to", "")).lower()
            if to not in IDS + ["down"]:
                self._send(400, json.dumps({"error": "to must be " + "|".join(IDS + ["down"])})); return
            do_switch(to)
            self._send(200, json.dumps({"ok": True, "to": to}))
        elif self.path.startswith("/api/default"):
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            pid = body.get("id")
            pid = str(pid).lower() if pid is not None else None
            if pid is not None and pid not in IDS:
                self._send(400, json.dumps({"error": "id must be null or " + "|".join(IDS)})); return
            self._send(200, json.dumps({"ok": True, "default": set_default(pid)}))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def log_message(self, *a):  # quiet
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
