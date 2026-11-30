# Reasoning-model gateway

An OpenAI-compatible proxy for reasoning models served by vLLM. When a response carries `reasoning`
but no `content`, it promotes the reasoning into `content`. It does this for plain JSON responses and at the end of SSE streams,
and marks the result with `x_promoted: true`. Everything else passes straight through: no buffering, no prompt rewriting, no state.

**Why:** Nemotron 3.5 Lightning skips its thinking block on long prompts (measured at 101K and 257K tokens).
With no delimiter, `--reasoning-parser` files the whole answer under `reasoning`. Clients that read only
`message.content` (VS Code extensions, chat UIs, agent frameworks) show an empty reply. Measured: **4 of 6**
empty direct from vLLM, **0 of 6** through the gateway.

```bash
docker build -t reasoning-gateway gateway/
docker run -d -p 127.0.0.1:8001:8001 -e UPSTREAM=http://<vllm-host>:8000 -e VLLM_API_KEY=... reasoning-gateway
```

Point clients at `:8001`, never at the model server directly. `GET /health` reports both the proxy and the
upstream (a proxy fronting a dead model is not healthy). Tests: `tests/test_gateway.py`.
