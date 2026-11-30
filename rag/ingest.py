#!/usr/bin/env python3
"""Ingest all GB10 project data + demo files into the on-box RAG store (agentmem-pg / gb10_docs).

Walks the five project roots + top-level ~/*.md + ~/.claude/plans, filters to curated source/docs
(excluding venvs/site-packages/model-weights/binaries/logs), chunks (markdown by headings, code by
line windows), embeds with bge-m3 (CPU), and upserts. Idempotent PER FILE: re-ingesting a path
replaces that file's chunks — no duplicates.

  python ingest.py            # ingest everything
  python ingest.py --stats    # just print current store stats
"""
import os
import sys
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rag_lib as R

HOME = os.path.expanduser("~")

ROOTS = [
    ("gb10-demo",        f"{HOME}/gb10-demo"),
    ("gb10-agent-stack", f"{HOME}/gb10-agent-stack"),
    ("gb10-agentic",     f"{HOME}/gb10-agentic"),
    ("qwen-hermes",      f"{HOME}/qwen-hermes"),
    ("gb10-switch",      f"{HOME}/gb10-switch"),
]
EXTRA_GLOBS = [                                   # loose top-level files, kept with project="home"
    ("home", f"{HOME}", r"^[^/]+\.md$"),          # ~/*.md  (CHECKPOINT, briefings, …)
]
PLANS_DIR = f"{HOME}/.claude/plans"

INCLUDE_EXT = {".md", ".py", ".sh", ".sql", ".yaml", ".yml", ".txt"}
INCLUDE_NAME = {"README", "CLAUDE.md", "Makefile"}
EXCLUDE_PARTS = {"env", ".venv", "venv", "site-packages", "__pycache__", "node_modules",
                 "models", "pgdata", "backups", ".git", "outputs", "logs", ".cache",
                 ".ipynb_checkpoints", ".pytest_cache", "dist", "build"}
MAX_BYTES = 400_000                               # skip pathologically large files (generated blobs)


def wanted(path: str) -> bool:
    parts = set(path.split(os.sep))
    if parts & EXCLUDE_PARTS:
        return False
    base = os.path.basename(path)
    _, ext = os.path.splitext(base)
    if ext.lower() in INCLUDE_EXT or base in INCLUDE_NAME or base.startswith("README"):
        try:
            return 0 < os.path.getsize(path) <= MAX_BYTES
        except OSError:
            return False
    return False


def discover():
    """Yield (project, abspath) for every curated file."""
    seen = set()
    for project, root in ROOTS:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_PARTS]
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                if p not in seen and wanted(p):
                    seen.add(p); yield project, p
    for project, root, pat in EXTRA_GLOBS:
        rx = re.compile(pat)
        for fn in os.listdir(root):
            p = os.path.join(root, fn)
            if os.path.isfile(p) and rx.match(fn) and p not in seen and wanted(p):
                seen.add(p); yield project, p
    if os.path.isdir(PLANS_DIR):
        for fn in os.listdir(PLANS_DIR):
            p = os.path.join(PLANS_DIR, fn)
            if p not in seen and wanted(p):
                seen.add(p); yield "plans", p


# ---- chunking --------------------------------------------------------------------------------

def chunk_markdown(text, max_chars=2400):
    """Split on level-1..3 headings; further split any oversized section by paragraphs."""
    sections = re.split(r"(?m)^(?=#{1,3} )", text)
    chunks = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if len(sec) <= max_chars:
            chunks.append(sec)
        else:
            buf = ""
            for para in re.split(r"\n\s*\n", sec):
                if len(buf) + len(para) + 2 > max_chars and buf:
                    chunks.append(buf.strip()); buf = ""
                buf += para + "\n\n"
            if buf.strip():
                chunks.append(buf.strip())
    return chunks


def chunk_lines(text, max_lines=60, overlap=8):
    """Line-window chunker for code/other, with overlap so definitions aren't cut mid-context."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return [text] if text.strip() else []
    chunks, i = [], 0
    while i < len(lines):
        window = "\n".join(lines[i:i + max_lines]).strip()
        if window:
            chunks.append(window)
        i += max_lines - overlap
    return chunks


def chunk_file(path, text):
    return chunk_markdown(text) if path.endswith(".md") else chunk_lines(text)


# ---- ingest ----------------------------------------------------------------------------------

def print_stats():
    rows = R.query_json("SELECT project, count(*)::int AS c FROM gb10_docs GROUP BY project ORDER BY 2 DESC")
    total = sum(r["c"] for r in rows)
    files = R.query_json("SELECT count(distinct path)::int AS f FROM gb10_docs")
    print(f"gb10_docs: {total} chunks · {files[0]['f'] if files else 0} files · {len(rows)} projects")
    for r in rows:
        print(f"  {r['project']:20} {r['c']}")


def _rows_sql(project, path, chunks, embs):
    """Build a DELETE+INSERT batch for one file (idempotent per path)."""
    q = R.sql_quote
    out = [f"DELETE FROM gb10_docs WHERE path='{q(path)}';"]
    vals = ",".join(
        f"('{q(project)}','{q(path)}',{ix},'{q(chunk)}','{R.vec_literal(emb)}')"
        for ix, (chunk, emb) in enumerate(zip(chunks, embs)))
    out.append("INSERT INTO gb10_docs(project,path,chunk_ix,content,embedding) VALUES " + vals + ";")
    return "\n".join(out)


def main():
    if "--stats" in sys.argv:
        print_stats(); return

    files = list(discover())
    print(f"Discovered {len(files)} curated files. Chunking + embedding (bge-m3, CPU)…")
    total_chunks = 0
    for n, (project, path) in enumerate(files, 1):
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except Exception as e:
            print(f"  skip {path}: {e}"); continue
        chunks = chunk_file(path, text)
        if not chunks:
            continue
        embs = R.embed(chunks)
        R.exec_sql("BEGIN;\n" + _rows_sql(project, path, chunks, embs) + "\nCOMMIT;")
        total_chunks += len(chunks)
        if n % 25 == 0 or n == len(files):
            print(f"  [{n}/{len(files)}] {total_chunks} chunks … {os.path.relpath(path, HOME)}")
    print(f"\nDone: {total_chunks} chunks from {len(files)} files.")
    print_stats()


if __name__ == "__main__":
    main()
