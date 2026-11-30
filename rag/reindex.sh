#!/usr/bin/env bash
# Force a full rebuild of the on-box RAG store (schema + re-ingest every curated file).
# ingest.py is idempotent per file, so this is safe to run any time the projects change.
set -uo pipefail
RAG_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${GB10_MCP_PYTHON:-$HOME/jupyterlab/.venv/bin/python}"
docker exec -i agentmem-pg psql -U agent -d agentmem < "$RAG_DIR/rag_schema.sql" >/dev/null 2>&1 || true
exec "$PY" "$RAG_DIR/ingest.py"
