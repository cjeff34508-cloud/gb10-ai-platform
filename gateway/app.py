"""
nemotron-gateway — an OpenAI-compatible proxy in front of the local vLLM server.

Why this exists
---------------
Nemotron 3.5 Lightning is a reasoning model served with `--reasoning-parser nemotron_v3`.
On short prompts it emits a thinking block and then its answer, and the parser splits them
cleanly into `message.reasoning` and `message.content`. On long prompts (measured at 101K
and 257K tokens) the model skips the thinking block and emits the answer directly. With no
delimiter to split on, the parser files the whole output under `reasoning` and leaves
`content` null.

The answer is correct and present — but any client that reads only `message.content`
(VS Code extensions, most chat UIs, most agent frameworks) renders an empty reply and
concludes the model is broken.

This proxy makes that invisible to clients: when a response carries reasoning but no
content, the reasoning is promoted into content. Everything downstream talks to this,
never to vLLM directly.

It is deliberately thin. It does not buffer whole responses, rewrite prompts, or hold
state. Anything it does not specifically handle is streamed straight through.
"""
from __future__ import annotations

import json
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

UPSTREAM = os.environ.get("UPSTREAM", "http://nemotron-vllm:8000")
UPSTREAM_KEY = os.environ.get("VLLM_API_KEY", "")

# Long-context replies take minutes to prefill; the default 5 s connect/read timeout
# would kill a legitimate 250K-token request.
TIMEOUT = httpx.Timeout(connect=10.0, read=3600.0, write=600.0, pool=10.0)

app = FastAPI(title="nemotron-gateway", docs_url=None, redoc_url=None)
_client: httpx.AsyncClient | None = None


@app.on_event("startup")
async def _startup() -> None:
    global _client
    _client = httpx.AsyncClient(base_url=UPSTREAM, timeout=TIMEOUT)


@app.on_event("shutdown")
async def _shutdown() -> None:
    if _client is not None:
        await _client.aclose()


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {UPSTREAM_KEY}"} if UPSTREAM_KEY else {}


@app.get("/health")
async def health():
    """Liveness for this proxy AND the model behind it — a proxy that is up but
    fronting a dead model is not healthy for any practical purpose."""
    try:
        r = await _client.get("/health", headers=_auth())
        return JSONResponse({"gateway": "ok", "upstream": r.status_code}, status_code=200
                            if r.status_code == 200 else 503)
    except Exception as exc:
        return JSONResponse({"gateway": "ok", "upstream": f"unreachable: {exc}"},
                            status_code=503)


def _promote(message: dict) -> dict:
    """Fill empty content from reasoning. Returns the message, mutated.

    `x_promoted` marks that this happened, so a UI can avoid rendering the same text
    twice (once as the thinking trace, once as the answer).
    """
    content = message.get("content")
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if (content is None or content == "") and reasoning:
        message["content"] = reasoning
        message["x_promoted"] = True
    return message


async def _passthrough(request: Request, path: str):
    body = await request.body()
    r = await _client.request(
        request.method, path, content=body,
        headers={**_auth(), "Content-Type": "application/json"},
    )
    return JSONResponse(
        json.loads(r.content) if r.content else {}, status_code=r.status_code
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()

    # Diagnostic aid, off unless DEBUG_TOOLS=1. Answers the one question that is
    # otherwise invisible from outside: is a client actually sending tool definitions,
    # or is it only *saying* it has no tools? Logs shape, never message content.
    if os.environ.get("DEBUG_TOOLS") == "1":
        tools = payload.get("tools") or []
        print(
            f"[debug] tools={len(tools)} "
            f"names={[t.get('function', {}).get('name') for t in tools][:12]} "
            f"tool_choice={payload.get('tool_choice')!r} "
            f"msgs={len(payload.get('messages') or [])}",
            flush=True,
        )

    if not payload.get("stream"):
        r = await _client.post("/v1/chat/completions", json=payload, headers=_auth())
        if r.status_code != 200:
            return JSONResponse(
                json.loads(r.content) if r.content else {}, status_code=r.status_code
            )
        data = r.json()
        for choice in data.get("choices", []):
            if "message" in choice:
                _promote(choice["message"])
        return JSONResponse(data)

    return StreamingResponse(
        _stream(payload),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _stream(payload: dict):
    """Relay the SSE stream, and repair it at the end if content never arrived.

    Reasoning deltas are forwarded live, so clients that render a thinking panel still
    get one. They are also accumulated: if the stream closes without a single content
    delta, the accumulated reasoning is emitted as one content delta before [DONE], so
    content-only clients still receive the answer.
    """
    saw_content = False
    reasoning_buf: list[str] = []
    template: dict | None = None

    async with _client.stream(
        "POST", "/v1/chat/completions", json=payload, headers=_auth()
    ) as r:
        if r.status_code != 200:
            raw = await r.aread()
            yield f"data: {raw.decode('utf-8', 'replace')}\n\n".encode()
            yield b"data: [DONE]\n\n"
            return

        async for line in r.aiter_lines():
            if not line:
                continue
            if not line.startswith("data: "):
                yield f"{line}\n".encode()
                continue

            data = line[6:]
            if data.strip() == "[DONE]":
                break

            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                yield f"{line}\n\n".encode()
                continue

            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    saw_content = True
                if delta.get("reasoning"):
                    reasoning_buf.append(delta["reasoning"])
                elif delta.get("reasoning_content"):
                    reasoning_buf.append(delta["reasoning_content"])

            # Keep a skeleton so a synthesized chunk carries matching ids/model.
            if template is None:
                template = {k: chunk.get(k) for k in ("id", "created", "model", "object")}

            yield f"data: {json.dumps(chunk)}\n\n".encode()

    if not saw_content and reasoning_buf:
        repair = {
            **(template or {}),
            "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": {"content": "".join(reasoning_buf), "x_promoted": True},
                "finish_reason": None,
            }],
        }
        yield f"data: {json.dumps(repair)}\n\n".encode()

    yield b"data: [DONE]\n\n"


@app.get("/v1/models")
async def models():
    r = await _client.get("/v1/models", headers=_auth())
    return JSONResponse(json.loads(r.content), status_code=r.status_code)


@app.post("/v1/completions")
async def completions(request: Request):
    return await _passthrough(request, "/v1/completions")


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    return await _passthrough(request, "/v1/embeddings")
