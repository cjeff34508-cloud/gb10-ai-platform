"""Nemotron on long prompts puts the whole answer in `reasoning` and leaves `content` null
(measured 4 of 6 calls). Content-only clients then show an empty reply. The gateway repairs it —
in plain JSON responses and at the end of SSE streams — and touches nothing else.
"""
import asyncio
import json

import httpx
import pytest

import app as gw


def mock_upstream(handler):
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://upstream")


def call(path, payload):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw.app), base_url="http://gw") as c:
            return await c.post(path, json=payload)
    return asyncio.run(go())


def completion(content, reasoning):
    return {"id": "x", "object": "chat.completion", "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "reasoning": reasoning}}]}


# ---------------------------------------------------------------- unit
@pytest.mark.parametrize("content", [None, ""])
def test_promote_fills_empty_content_from_reasoning(content):
    m = gw._promote({"content": content, "reasoning": "the answer"})
    assert m["content"] == "the answer" and m["x_promoted"] is True


def test_promote_accepts_reasoning_content_alias():
    assert gw._promote({"content": None, "reasoning_content": "a"})["content"] == "a"


def test_promote_never_overwrites_real_content():
    m = gw._promote({"content": "real", "reasoning": "thinking"})
    assert m["content"] == "real" and "x_promoted" not in m


# ----------------------------------------------------------- non-stream
def test_non_stream_null_content_is_repaired():
    mock_upstream(lambda req: httpx.Response(200, json=completion(None, "42")))
    msg = call("/v1/chat/completions", {"messages": []}).json()["choices"][0]["message"]
    assert msg["content"] == "42" and msg["x_promoted"]


def test_upstream_errors_pass_through_unchanged():
    mock_upstream(lambda req: httpx.Response(400, json={"error": "context too long"}))
    r = call("/v1/chat/completions", {"messages": []})
    assert r.status_code == 400 and r.json() == {"error": "context too long"}


# --------------------------------------------------------------- stream
def sse(*chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return lambda req: httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def chunk(**delta):
    return {"id": "s1", "object": "chat.completion.chunk", "model": "m", "created": 1,
            "choices": [{"index": 0, "delta": delta}]}


def events(resp):
    out = []
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line[6:] != "[DONE]":
            out.append(json.loads(line[6:]))
    return out, resp.text.rstrip().endswith("data: [DONE]")


def test_stream_with_only_reasoning_gets_a_synthesized_content_delta():
    mock_upstream(sse(chunk(reasoning="Paris "), chunk(reasoning="is the capital.")))
    evs, done = events(call("/v1/chat/completions", {"stream": True, "messages": []}))
    assert done
    assert [e["choices"][0]["delta"].get("reasoning") for e in evs[:2]] == ["Paris ", "is the capital."]  # live
    repair = evs[-1]
    assert repair["choices"][0]["delta"] == {"content": "Paris is the capital.", "x_promoted": True}
    assert repair["id"] == "s1" and repair["model"] == "m"                    # ids carried over


def test_stream_with_real_content_is_not_touched():
    mock_upstream(sse(chunk(reasoning="hmm"), chunk(content="Paris.")))
    evs, done = events(call("/v1/chat/completions", {"stream": True, "messages": []}))
    assert done and len(evs) == 2
    assert not any(e["choices"][0]["delta"].get("x_promoted") for e in evs)
