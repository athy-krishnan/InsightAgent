# InsightAgent

An AI research copilot built end-to-end as a learning project: a classic ML query router, a RAG pipeline over private documents, tool-calling for live data, and an agent loop that ties it together — deployed as a real service.

## Architecture

```
User query
   │
   ▼
[Router]  ── scikit-learn classifier: simple lookup / research task / action
   │
   ├── simple ──► RAG-only answer (fast, cheap)
   │
   └── complex ──► [Agent loop]
                      ├── retrieves from [Vector store] when it needs grounded facts
                      ├── calls [Tools] (web search, calculator, save-note) when it needs
                      │     live or computed data
                      └── keeps short-term memory across turns
   │
   ▼
[FastAPI service] ── [Streamlit UI]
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

## Setup

```bash
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # then fill in ANTHROPIC_API_KEY
```

## Status

Build log, stage by stage, lives in this README as we go (updated at the end of each milestone).

- [x] Design: scope, requirements, architecture
- [x] Environment & repo scaffold
- [ ] ML query router
- [ ] RAG pipeline
- [ ] Tool-calling layer
- [ ] Agent orchestration
- [ ] API + UI
- [ ] Testing & eval harness
- [ ] Deployment
