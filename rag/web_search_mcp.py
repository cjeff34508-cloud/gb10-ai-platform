#!/usr/bin/env python3
"""MCP server for web search + RAG, extending the on-box GB10 infrastructure.

Provides four tools that Cline (running on Laguna S-2.1) can discover and call:

  web_search(query, num_results)      SearxNG metasearch -> formatted snippets
  web_fetch(url, max_chars)           Fetch a URL -> readable plain text
  web_rag_search(query, k)            Local docs + web cache, live-search fallback
  web_rag_index(url, query)           Fetch + embed + store in pgvector for future

Runs in the jupyterlab venv (has mcp 2.x, httpx, transformers, psycopg2, bs4).
CPU-only: CUDA_VISIBLE_DEVICES="" is set BEFORE importing rag_lib, so bge-m3
embeddings never touch the GPU that Laguna S-2.1 (92.9 GiB) occupies.

JSON-RPC 2.0 over stdio -- same protocol shape as mcp_rag_server.py.
Logs go to stderr; only JSON-RPC frames go to stdout.
"""
import sys
import json
import os

# --- CPU-only guard: must precede any torch/transformers import ---
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rag_lib as R  # reuse bge-m3 embeddings + pgvector access (agentmem-pg)

import httpx
from bs4 import BeautifulSoup

SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8004/search")
PAGE_TIMEOUT = float(os.environ.get("WEB_FETCH_TIMEOUT", "30"))
MAX_FETCH_BYTES = int(os.environ.get("WEB_FETCH_MAX_BYTES", str(2 * 1024 * 1024)))
FETCH_UA = "Mozilla/5.0 (X11; Linux aarch64) gw10-web-search-mcp/1.0"

# --- MCP protocol plumbing (same zero-dep pattern as mcp_rag_server.py) ---
SERVER_INFO = {"name": "gb10-web-search", "version": "1.0.0"}

TOOLS = [
    {
        "name": "web_search",
        "description": (
            "Search the web via SearxNG metasearch (Google, Bing, DuckDuckGo, Brave, "
            "Wikipedia). Use this for current events, real-time scores, recent news, "
            "or anything not covered in local docs. Returns up to N results with title, "
            "URL, content snippet, and source engine."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query keywords."},
                "num_results": {"type": "integer",
                    "description": "Max results (5-20, default 8).", "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": (
            "Fetch a single URL and return its readable text content (HTML stripped, "
            "scripts/styles removed). Best for getting full content of a page found "
            "via web_search. Returns plain text with preview + full content."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL to fetch (http/https)."},
                "max_chars": {"type": "integer",
                    "description": "Truncate to N chars (default 8000).", "default": 8000},
            },
            "required": ["url"],
        },
    },
    {
        "name": "web_rag_search",
        "description": (
            "Search local GB10 docs + web cache, with live-search fallback. If local "
            "or cached results are empty, transparently falls back to SearxNG. Use "
            "for questions about this machine AND general queries where some local "
            "context might exist."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up."},
                "k": {"type": "integer",
                    "description": "Top results (default 5, max 10).", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_rag_index",
        "description": (
            "Fetch a URL, chunk it, embed each chunk with BAAI/bge-m3 (CPU), and store "
            "in pgvector so future web_rag_search calls return this content from cache. "
            "Use after finding a useful page via web_search to make it permanently "
            "searchable."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to fetch and index."},
                "query": {"type": "string",
                    "description": "Anchor text for retrieval (default: the URL).",
                    "default": ""},
            },
            "required": ["url"],
        },
    },
]


def log(*a): print(*a, file=sys.stderr, flush=True)
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
def result(_id, r): send({"jsonrpc": "2.0", "id": _id, "result": r})
def error(_id, c, m): send({"jsonrpc": "2.0", "id": _id, "error": {"code": c, "message": m}})
def text_content(text):
    return {"content": [{"type": "text", "text": text}], "isError": False}
def error_content(text):
    return {"content": [{"type": "text", "text": f"ERROR: {text}"}], "isError": True}


def ensure_web_table():
    """Create web_docs table if missing (idempotent)."""
    sql = """
        CREATE TABLE IF NOT EXISTS web_docs (
        id         BIGSERIAL PRIMARY KEY,
        source     TEXT,                 -- URL
        anchor     TEXT,                 -- short description / query that led here
        content    TEXT,                 -- extracted page text
        embedding  VECTOR(1024),         -- bge-m3 dense (cosine-normalized)
        created_at TIMESTAMPTZ DEFAULT now()
    );
    CREATE INDEX IF NOT EXISTS web_docs_emb_idx
        ON web_docs USING hnsw (embedding vector_cosine_ops);
    """
    try:
        R.exec_sql(sql)
        log("[web_search_mcp] web_docs table ready")
    except Exception as e:
                log(f"[web_search_mcp] table init warning: {e}")


# --- Tool: web_search ---
def do_web_search(args):
    """Query SearxNG JSON API and return formatted results."""
    query = (args or {}).get("query", "").strip()
    if not query:
        return error_content("query parameter is required")
    num = int((args or {}).get("num_results", 8))
    num = max(1, min(num, 20))

    try:
        resp = httpx.get(
            SEARXNG_URL,
            params={"q": query, "format": "json"},
            timeout=PAGE_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": FETCH_UA},
        )
        data = resp.json()
    except Exception as e:
        return error_content(f"SearxNNG query failed: {e}")

    results = data.get("results", [])[:num]
    if not results:
        info = data.get("info", "")
        msg = f"No results for: {query}"
        if info:
            msg += f"\n(info: {info})"
        return text_content(msg)

    engines = sorted(set(r.get("engine", "?") for r in results))
    blocks = [f"SearxNG results for: {query}\n({len(results)} results from {', '.join(engines)})"]
    for i, r in enumerate(results, 1):
        title = r.get("title", "Untitled")
        url = r.get("url", "")
        content = r.get("content", "")
        engine = r.get("engine", "?")
        published = r.get("publishedDate", "")
        snippet = (content or "").strip() if content else "(no snippet)"
        if len(snippet) > 300:
            snippet = snippet[:300] + " ..."
        line = f"{i}. [{engine}] {title}\n"
        if url:
            line += f"   URL: {url}\n"
        if published:
            line += f"   Published: {published}\n"
        line += f"   Snippet: {snippet}\n"
        blocks.append(line)

        return text_content("\n---\n".join(blocks))


# --- Tool: web_fetch ---
def _html_to_text(html_bytes):
    """Strip HTML to readable text using BeautifulSoup."""
    soup = BeautifulSoup(html_bytes, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "aside",
                     "header", "footer", "form", "button", "iframe", "img"]):
        tag.decompose()
    for selector in ["article", "main", "main#content", "div#main", "body"]:
        el = soup.select_one(selector)
        if el:
            soup = el
            break
    text = soup.get_text(separator="\n", strip=True)
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(lines)


def do_web_fetch(args):
    """Fetch a URL and return readable text."""
    url = (args or {}).get("url", "").strip()
    if not url:
        return error_content("url parameter is required")
    if not url.startswith(("http://", "https://")):
        return error_content("URL must start with http:// or https://")
    max_chars = int((args or {}).get("max_chars", 8000))
    max_chars = min(max(500, max_chars), 64000)

    try:
        resp = httpx.get(
            url,
            timeout=PAGE_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": FETCH_UA, "Accept": "text/html;q=0.9,*/*;q=0.8"},
        )
        resp.raise_for_status()
    except Exception as e:
        return error_content(f"Fetch failed for {url}: {e}")

    # Truncate large responses
    raw = resp.content
    if len(raw) > MAX_FETCH_BYTES:
        raw = raw[:MAX_FETCH_BYTES]

    ctype = resp.headers.get("Content-Type", "")
    if "json" in ctype:
        try:
            text = json.dumps(resp.json(), indent=2, ensure_ascii=False)
        except Exception:
            text = resp.text
    elif any(t in ctype for t in ("text/html", "text/plain", "xml")):
        text = _html_to_text(resp.content)
    else:
        text = resp.text[:max_chars]

    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]"

    lines = text.splitlines()
    preview = "\n".join(lines[:3]) + ("\n..." if len(lines) > 3 else "")
    summary = (f"Fetched: {url}\n"
               f"Chars: {len(text)} | Lines: {len(lines)}\n\n"
               f"Preview:\n{preview}\n\n"
                              f"Full content:\n{text}")
    return text_content(summary)



# --- Tool: web_rag_search ---
def _search_local_docs(query, k):
    """Search the existing gb10_docs table."""
    qv = R.vec_literal(R.embed([query])[0])
    sql = (f"SELECT project, path, content, "
           f"round((1-(embedding <=> '{qv}'::vector))::numeric, 3) AS sim "
           f"FROM gb10_docs ORDER BY embedding <=> '{qv}'::vector LIMIT {k}")
    return R.query_json(sql)


def _search_web_docs(query, k):
    """Search the web_docs cache table."""
    qv = R.vec_literal(R.embed([query])[0])
    sql = (f"SELECT source, anchor, content, "
           f"round((1-(embedding <=> '{qv}'::vector))::numeric, 3) AS sim "
           f"FROM web_docs ORDER BY embedding <=> '{qv}'::vector LIMIT {k}")
    return R.query_json(sql)


def do_web_rag_search(args):
    """Search local docs + web cache, fall back to live search."""
    query = (args or {}).get("query", "").strip()
    if not query:
        return error_content("query parameter is required")
    k = int((args or {}).get("k", 5))
    k = max(1, min(k, 10))

    blocks = [f"RAG search for: {query}\n"]
    found_any = False

    # 1. Local docs
    try:
        local = _search_local_docs(query, k)
        if local:
            found_any = True
            home = os.path.expanduser("~")
            blocks.append(f"=== Local KB ({len(local)} matches) ===\n")
            for r in local:
                rel = os.path.relpath(r.get("path", ""), home)
                sim = float(r.get("sim", 0))
                snippet = (r.get("content") or "").strip()[:400]
                blocks.append(f"[{sim:.2f}] {r.get('project','?')} ~/{rel}\n{snippet}\n")
    except Exception as e:
        blocks.append(f"Local KB search error: {e}\n")

    # 2. Web cache
    try:
        cached = _search_web_docs(query, k)
        if cached:
            found_any = True
            blocks.append(f"=== Web Cache ({len(cached)} matches) ===\n")
            for r in cached:
                sim = float(r.get("sim", 0))
                snippet = (r.get("content") or "").strip()[:400]
                blocks.append(f"[{sim:.2f}] {r.get('source','?')} - {r.get('anchor','')}\n{snippet}\n")
    except Exception as e:
        blocks.append(f"Web cache search error: {e}\n")

    # 3. Live fallback if nothing found
    if not found_any:
        blocks.append("=== Live Web Search (no local/cache hits) ===\n")
        live = do_web_search({"query": query, "num_results": min(k * 2, 12)})
        blocks.append(live["content"][0]["text"])

        return text_content("\n---\n".join(b for b in blocks if b))


# --- Tool: web_rag_index ---
def do_web_rag_index(args):
    """Fetch a URL, chunk, embed, and store in pgvector."""
    url = (args or {}).get("url", "").strip()
    if not url:
        return error_content("url parameter is required")
    anchor = (args or {}).get("query", "").strip() or url

    # Fetch the page
    fetch_result = do_web_fetch({"url": url, "max_chars": 30000})
    if fetch_result.get("isError"):
        return fetch_result
    page_text = fetch_result["content"][0]["text"]

    # Strip the summary prefix to get raw content
    marker = "Full content:\n"
    idx = page_text.find(marker)
    if idx >= 0:
        page_text = page_text[idx + len(marker):]
    page_text = page_text.rstrip().removesuffix("...[truncated]").rstrip()

    if len(page_text) < 100:
        return error_content(f"Page content too short ({len(page_text)} chars): {url}")

    # Chunk: ~2000 chars per chunk (~500 tokens)
    chunk_size = int(os.environ.get("WEB_CHUNK_CHARS", "2000"))
    chunks = [page_text[i:i + chunk_size] for i in range(0, len(page_text), chunk_size)]
    if not chunks:
        return error_content(f"No chunks extracted from: {url}")

    # Embed all chunks (CPU-only via bge-m3)
    try:
        embeddings = R.embed(chunks)
    except Exception as e:
        return error_content(f"Embedding failed: {e}")

    # Store in pgvector
    ensure_web_table()
    inserted = 0
    for chunk, vec in zip(chunks, embeddings):
        vec_lit = R.vec_literal(vec)
        content_esc = R.sql_quote(chunk)
        anchor_esc = R.sql_quote(anchor)
        url_esc = R.sql_quote(url)
        try:
            R.exec_sql(
                f"INSERT INTO web_docs (source, anchor, content, embedding) "
                f"VALUES ('{url_esc}', '{anchor_esc}', '{content_esc}', "
                f"'{vec_lit}'::vector);"
            )
            inserted += 1
        except Exception:
            pass

    text = (f"Indexed {inserted}/{len(chunks)} chunks from {url}\n"
            f"Anchor: {anchor}\n"
            f"Chars: {len(page_text)} | Model: BAAI/bge-m3 (1024-dim, CPU)\n"
            f"Now searchable via web_rag_search(\"{anchor[:60]}\").")
    return text_content(text)


# --- Main dispatch ---
def main():
    ensure_web_table()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            log("bad json:", e)
            continue
        method = req.get("method")
        _id = req.get("id")
        notif = "id" not in req
        try:
            if method == "initialize":
                pv = (req.get("params") or {}).get("protocolVersion", "2024-11-05")
                result(_id, {
                    "protocolVersion": pv,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                })
            elif method in ("notifications/initialized", "initialized", "ping"):
                if method == "ping":
                    result(_id, {})
            elif method == "tools/list":
                result(_id, {"tools": TOOLS})
            elif method == "tools/call":
                params = req.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                handlers = {
                    "web_search": do_web_search,
                    "web_fetch": do_web_fetch,
                    "web_rag_search": do_web_rag_search,
                    "web_rag_index": do_web_rag_index,
                }
                if name not in handlers:
                    error(_id, -32602, f"unknown tool: {name}")
                else:
                    res = handlers[name](args)
                    result(_id, res)
            elif notif:
                pass
            else:
                error(_id, -32601, f"method not found: {method}")
        except Exception as e:
            log("handler error:", e)
            if not notif:
                error(_id, -32603, f"internal error: {e}")


if __name__ == "__main__":
    main()

