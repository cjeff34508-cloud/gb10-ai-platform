#!/usr/bin/env bash
# Bring up the on-box RAG substrate for Qwen-Hermes: ensure the pgvector DB is running, the
# gb10_docs schema exists, and the store is ingested. Idempotent — safe to run any time.
# The RAG itself is served to Hermes as an MCP tool (mcp_rag_server.py, registered via `hermes mcp
# add rag`), spawned on demand by Hermes; there is no long-running RAG daemon to start here.
set -uo pipefail
RAG_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${GB10_MCP_PYTHON:-$HOME/jupyterlab/.venv/bin/python}"
STACK="$HOME/gb10-agent-stack"

# 1. pgvector DB (owned by the agent-stack; reused here). proj-switch hermes does NOT start it.
if ! docker ps --format '{{.Names}}' | grep -q '^agentmem-pg$'; then
  echo "Starting agentmem-pg…"
  docker start agentmem-pg >/dev/null 2>&1 || bash "$STACK/scripts/serve_postgres.sh"
fi
for i in $(seq 1 30); do
  docker exec agentmem-pg pg_isready -U agent -d agentmem >/dev/null 2>&1 && break; sleep 1
done

# 2. schema
docker exec -i agentmem-pg psql -U agent -d agentmem < "$RAG_DIR/rag_schema.sql" >/dev/null 2>&1 \
  && echo "✓ gb10_docs schema present"

# 3. ingest if empty
n=$(docker exec agentmem-pg psql -U agent -d agentmem -tAc "SELECT count(*) FROM gb10_docs" 2>/dev/null || echo 0)
if [ "${n:-0}" -eq 0 ]; then
  echo "gb10_docs empty — ingesting (bge-m3, CPU)…"
  "$PY" "$RAG_DIR/ingest.py"
else
  echo "✓ gb10_docs already populated ($n chunks). Use reindex.sh to rebuild."
fi
echo
echo "Register the RAG tool with Hermes (once):"
echo "  hermes mcp add rag --command $PY --args $RAG_DIR/mcp_rag_server.py"
echo "  hermes mcp test rag"
