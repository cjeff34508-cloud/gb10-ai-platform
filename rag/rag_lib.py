"""Shared RAG helpers for the on-box GB10 doc store: Postgres (loopback) + bge-m3 embeddings.

Mirrors gb10-agent-stack/scripts/mem_lib.py, but uses BAAI/bge-m3 (1024-dim dense) instead of
MiniLM (384-dim), and stores into a SEPARATE table (gb10_docs) so it never touches the personas'
`summaries`. Dense-only via the already-installed `transformers` (CLS pooling + L2-norm) — no
FlagEmbedding / sentence-transformers needed.

CPU ONLY. `CUDA_VISIBLE_DEVICES=""` is forced at import so bge-m3 can never grab the GPU while the
30B (or any vLLM) owns it — the box runs one heavy GPU workload at a time.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # keep the GPU for the LLM; embeddings are CPU
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import subprocess

# DB access goes through the container's LOCAL trusted socket via `docker exec psql`, not host TCP.
# The shared agentmem-pg's pg_hba trusts only 127.0.0.1/::1 (the container's own loopback); a
# host->container TCP connection arrives via the docker gateway and hits a scram rule whose stored
# password isn't the documented one. `docker exec` hits the `local ... trust` line, so we never
# touch credentials. (Same reason the agent-stack's mem_lib would fail host TCP — latent bug.)
CONTAINER = os.environ.get("GB10_PG_CONTAINER", "agentmem-pg")
DBU = "agent"
DBN = "agentmem"

EMBED_MODEL = os.environ.get("GB10_RAG_EMBED_MODEL", "BAAI/bge-m3")
EMBED_DIM = 1024                                   # bge-m3 dense dimension
_MAXLEN = int(os.environ.get("GB10_RAG_MAXLEN", "1024"))  # tokens per chunk fed to the encoder
_tok = _mod = None


def vec_literal(a):
    return "[" + ",".join(f"{float(x):.6f}" for x in a) + "]"


def sql_quote(s: str) -> str:
    """Escape a Python str for a single-quoted SQL literal (double the single quotes)."""
    return s.replace("'", "''")


def exec_sql(sql_text: str) -> None:
    """Run a (possibly multi-statement) SQL script via the container's trusted local socket."""
    p = subprocess.run(
        ["docker", "exec", "-i", CONTAINER, "psql", "-v", "ON_ERROR_STOP=1", "-U", DBU, "-d", DBN],
        input=sql_text, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"psql failed: {(p.stderr or p.stdout).strip()[:400]}")


def query_json(select_sql: str):
    """Run a SELECT, returning rows as a list of dicts (via json_agg — robust to newlines in text)."""
    wrapped = f"SELECT coalesce(json_agg(t),'[]') FROM ({select_sql}) t;"
    p = subprocess.run(
        ["docker", "exec", CONTAINER, "psql", "-tAqc", wrapped, "-U", DBU, "-d", DBN],
        capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f"psql query failed: {(p.stderr or p.stdout).strip()[:400]}")
    return json.loads(p.stdout.strip() or "[]")


def _load():
    global _tok, _mod
    if _mod is None:
        import torch
        from transformers import AutoTokenizer, AutoModel
        _tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
        _mod = AutoModel.from_pretrained(EMBED_MODEL).eval()
        torch.set_num_threads(int(os.environ.get("GB10_RAG_THREADS", str(os.cpu_count() or 8))))


def embed(texts, batch_size=16):
    """list[str] -> list[list[float]], 1024-dim, L2-normalized. bge-m3 dense = normalized CLS token.

    bge-m3 uses SYMMETRIC encoding for retrieval — no query/passage instruction prefix (unlike
    bge-v1.5), so the same call embeds both documents and queries.
    """
    _load()
    import torch
    out_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = _tok(batch, padding=True, truncation=True, max_length=_MAXLEN, return_tensors="pt")
        with torch.no_grad():
            hidden = _mod(**enc).last_hidden_state          # [B, T, 1024]
        cls = hidden[:, 0]                                   # bge-m3 dense = the CLS/[0] token
        cls = torch.nn.functional.normalize(cls, dim=1)
        out_vecs.extend(cls.cpu().numpy().tolist())
    return out_vecs


if __name__ == "__main__":
    v = embed(["hello from the GB10", "what util does the personas server run at"])
    print(f"model={EMBED_MODEL}  vectors={len(v)}  dim={len(v[0])}  |v0|~{sum(x*x for x in v[0])**0.5:.3f}")
