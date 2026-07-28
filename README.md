# InsightAgent

An AI research copilot built end-to-end as a learning project: a classic ML query router, a RAG pipeline over private documents, tool-calling for live data, and an agent loop that ties it together — deployed as a real service.

See `REQUIREMENTS.md` for full scope, architecture, and the build-phase checklist.

## Setup

```bash
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # then fill in ANTHROPIC_API_KEY
```

## Project layout

```
src/insightagent/
  router/    # ML classifier that routes queries
  rag/       # document ingestion, embeddings, retrieval
  tools/     # tool definitions the agent can call
  agent/     # orchestration loop
  api/       # FastAPI app
data/
  raw/       # source documents
  processed/ # chunked/embedded data
models/      # trained classifier artifacts
tests/       # unit + eval tests
```
