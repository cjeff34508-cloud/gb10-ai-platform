-- On-box RAG store over all GB10 project data + demo files.
-- Separate from the personas' `summaries` table. pgvector 1024-dim (bge-m3 dense). Loopback DB.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS gb10_docs (
  id         BIGSERIAL PRIMARY KEY,
  project    TEXT,                 -- e.g. gb10-agentic, qwen-hermes, home
  path       TEXT,                 -- absolute source path (citation)
  chunk_ix   INT,                  -- 0-based chunk index within the file
  content    TEXT,
  embedding  vector(1024),
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS gb10_docs_path_idx  ON gb10_docs(path);
CREATE INDEX IF NOT EXISTS gb10_docs_embed_idx ON gb10_docs USING hnsw (embedding vector_cosine_ops);
