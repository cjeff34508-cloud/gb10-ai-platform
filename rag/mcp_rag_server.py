#!/usr/bin/env python3
"""Zero-dependency stdio MCP server exposing on-box RAG search over all GB10 project data.

Tool `search_gb10_docs(query, k)` → bge-m3 CPU embed → pgvector top-k over `gb10_docs` → returns the
matching chunks with `project · path` citations + cosine similarity. Everything on-box; nothing
leaves the machine. JSON-RPC 2.0, newline-delimited, stdout only (logs to stderr).

Registered with the Hermes agent:
  hermes mcp add rag --command ~/.venv-ml/bin/python \
                     --args <repo>/rag/mcp_rag_server.py
Runs in the jupyterlab venv (needs transformers + psycopg2). CPU embeddings (GPU stays with the 30B).
"""
import sys
import json
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SERVER_INFO = {"name": "gb10-rag", "version": "1.0.0"}
TOOLS = [{
    "name": "search_gb10_docs",
    "description": ("Search the on-box knowledge base of ALL this GB10/DGX-Spark box's project source "
                    "and docs (gb10-demo, gb10-agent-stack, gb10-agentic, qwen-hermes, gb10-switch, plus "
                    "checkpoints/plans). Use whenever the user asks about THIS box, its projects, design "
                    "decisions, footguns, ports, configs, or demo files. Returns the most relevant "
                    "excerpts with their source file paths — cite them."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look up about the GB10 projects."},
            "k": {"type": "integer", "description": "How many excerpts to return (default 5)."},
        },
        "required": ["query"],
    },
}]


def log(*a): print(*a, file=sys.stderr, flush=True)
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
def result(_id, r): send({"jsonrpc": "2.0", "id": _id, "result": r})
def error(_id, c, m): send({"jsonrpc": "2.0", "id": _id, "error": {"code": c, "message": m}})


def do_search(args):
    query = (args or {}).get("query", "").strip()
    if not query:
        return {"content": [{"type": "text", "text": "error: query is required"}], "isError": True}
    k = int((args or {}).get("k", 5) or 5)
    k = max(1, min(k, 12))
    try:
        import rag_lib as R
        qv = R.vec_literal(R.embed([query])[0])
        rows = R.query_json(
            "SELECT project, path, content, round((1-(embedding <=> '" + qv + "'::vector))::numeric, 3) AS sim "
            "FROM gb10_docs ORDER BY embedding <=> '" + qv + "'::vector LIMIT " + str(k))
    except Exception as e:
        return {"content": [{"type": "text", "text": f"search error: {e}"}], "isError": True}
    if not rows:
        return {"content": [{"type": "text", "text": "No matching on-box docs (is gb10_docs ingested?)."}]}
    home = os.path.expanduser("~")
    blocks = []
    for r in rows:
        rel = os.path.relpath(r["path"], home)
        snippet = (r["content"] or "").strip()
        if len(snippet) > 1200:
            snippet = snippet[:1200] + " …"
        blocks.append(f"[{float(r['sim']):.2f}] {r['project']} · ~/{rel}\n{snippet}")
    text = f"Top {len(rows)} on-box matches for: {query}\n\n" + "\n\n---\n\n".join(blocks)
    return {"content": [{"type": "text", "text": text}]}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            log("bad json:", e); continue
        m, _id = req.get("method"), req.get("id")
        notif = "id" not in req
        try:
            if m == "initialize":
                pv = (req.get("params") or {}).get("protocolVersion", "2024-11-05")
                result(_id, {"protocolVersion": pv,
                             "capabilities": {"tools": {"listChanged": False}},
                             "serverInfo": SERVER_INFO})
            elif m in ("notifications/initialized", "initialized"):
                pass
            elif m == "ping":
                result(_id, {})
            elif m == "tools/list":
                result(_id, {"tools": TOOLS})
            elif m == "tools/call":
                p = req.get("params") or {}
                if p.get("name") != "search_gb10_docs":
                    error(_id, -32602, f"unknown tool: {p.get('name')}")
                else:
                    result(_id, do_search(p.get("arguments")))
            elif notif:
                pass
            else:
                error(_id, -32601, f"method not found: {m}")
        except Exception as e:
            log("handler error:", e)
            if not notif:
                error(_id, -32603, f"internal error: {e}")


if __name__ == "__main__":
    main()
