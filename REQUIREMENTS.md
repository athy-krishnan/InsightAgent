# InsightAgent — Project Requirements & Design Reference

Living reference for the project. Update the checklist at the bottom as stages complete.

## 1. What this is

An AI research copilot, built from scratch as a learning project, that combines everything a modern AI product needs:

- a classic ML model (a query-routing classifier, trained by hand, not prompted)
- a RAG pipeline (retrieval-augmented generation over private documents)
- tool-calling (the LLM invokes external tools — web search, calculator, note-saving)
- an agent loop (multi-step reasoning that plans, retrieves, and calls tools)

It ingests a set of documents, answers questions grounded in them with citations, escalates to live tools when the documents don't have the answer, and ships as a deployed, monitored production service — not just a notebook demo.

## 2. Learning objective

The point of this project is not the finished app — it's understanding every layer well enough to explain and rebuild it. Concretely: go from beginner to being able to design, build, test, and deploy an AI product independently, without relying on a framework as a black box.

**Working method:** for each component, I explain the concept first. Then I create a file skeleton — function signatures, docstrings, and `TODO` comments marking exactly what to implement — and you write the logic yourself in VS Code. You share the file back (I have direct file access to the project folder, so I can just read it once you save) and I review it, point out bugs or better patterns, and only then do we move to the next piece.

## 3. Functional requirements

- Answer questions from a private document set (PDFs, text files) with citations back to the source chunk.
- Route each query through a trained classifier: simple factual lookup vs. multi-step research task vs. action request — not every query should pay for the full agent loop.
- Escalate to a web search tool when the document set doesn't contain the answer.
- Execute at least one real action via tool-calling (e.g., saving a generated summary as a file).
- Refuse gracefully and say so when it genuinely can't help, rather than guessing.
- Expose the assistant through an API and a minimal chat UI.

## 4. Non-functional requirements

- **Latency:** establish a baseline p95 response time once the first working version exists, then set a concrete target.
- **Cost:** track token/API cost per query from day one.
- **Groundedness:** an answer must never cite a source it didn't actually retrieve. This gets verified in the eval harness, not just eyeballed.
- **Basic robustness:** rate limiting on the API; treat tool outputs (e.g., web search results) as untrusted input, since they can contain injected instructions.

## 5. Out of scope (deliberately)

- Multi-user authentication / accounts
- Fine-tuning a foundation model
- A mobile app
- Horizontal scaling beyond a single small production instance

Keeping scope tight is itself a design decision — it's what makes "production-ready" achievable for a solo learner instead of an open-ended slog.

## 6. Architecture

```
User query
   |
   v
[Router] -- scikit-learn classifier: simple lookup / research task / action
   |
   +-- simple  --> RAG-only answer (fast, cheap)
   |
   +-- complex --> [Agent loop]
                      |-- retrieves from [Vector store] for grounded facts
                      |-- calls [Tools] (web search, calculator, save-note)
                      |     for live or computed data
                      \-- keeps short-term memory across turns
   |
   v
[FastAPI service] -- [Streamlit UI]
```

Everything sits behind logging/tracing so every request's full trajectory (which route, which chunks retrieved, which tools called) is inspectable after the fact.

## 7. Deployment lifecycle (one request, end to end)

The diagram in section 6 shows the logical flow of a query through the code. This shows the same request as it actually crosses physical machines once deployed — three separate services, each hosted independently, talking to each other only over HTTP:

```
Browser (visitor)
   |
   |  loads UI, password gate (check_password())
   v
[Streamlit Community Cloud]  -- hosts & runs streamlit_app.py
   |
   |  HTTPS POST /chat  { session_id, message }
   |  header: X-Api-Key
   v
[Render]  -- hosts uvicorn, which runs FastAPI (src/insightagent/api/app.py)
   |
   |-- verify_api_key()      -- reject (401) if header missing/wrong
   |-- check_rate_limit()    -- reject (429) if session over quota
   v
chat()  ->  handle_query()  ->  router_pipeline.predict()
   |
   +-- simple_lookup  -->  answer_question()
   |        |-- query_collection()   -> [Chroma -- local to this Render instance]
   |        \-- generate_answer()    -> [Anthropic API -- external service]
   |
   \-- research_task /
       action_request  -->  run_agent_loop()
                |-- search_documents  -> [Chroma -- local]
                |-- calculator, save_note -> local Python, no network call
                |-- web_search        -> [Anthropic API -- server-side tool]
                \-- messages.create() -> [Anthropic API -- external, each round]
   |
   v
SESSIONS[session_id] updated with new messages; JSON response built
   |
   v
back through Render (uvicorn)  -->  Streamlit Community Cloud  -->  Browser
                                                                     (answer rendered,
                                                                      history updated)
```

Three genuinely separate physical machines are involved on every single request: the visitor's own device, Render's server (FastAPI/uvicorn/Chroma/your Python code all run together here), and Anthropic's servers. Each only knows how to talk to the others through the specific contract we built for it (the `/chat` JSON shape and `X-Api-Key` header, or the Anthropic SDK's request format) -- none of them has any deeper knowledge of how the other actually works internally.

## 8. Tech stack and why

| Layer | Choice | Why |
|---|---|---|
| Language | Python | Standard for ML/LLM tooling, most learning material assumes it |
| LLM | Claude API | Reasoning + native tool-calling support |
| Classifier | scikit-learn | Lightweight, fast to train locally, fully inspectable — no black box |
| Vector store | Chroma | Runs locally, no infra to manage while learning |
| Backend | FastAPI | Minimal, explicit, good for understanding what's actually happening in a request |
| UI | Streamlit | Fastest path to a clickable interface without frontend overhead |
| Containerization | Docker | Needed for any real deployment |
| CI | GitHub Actions | Free, standard, integrates directly with the repo |
| Hosting | Render or Fly.io | Free tier, simple deploy path |

## 9. Project structure

```
InsightAgent/
  REQUIREMENTS.md      <- this file
  README.md            <- setup instructions, quick reference
  requirements.txt
  .env.example
  src/insightagent/
    router/             query classifier
    rag/                ingestion, embeddings, retrieval
    tools/              tool definitions
    agent/              orchestration loop
    api/                FastAPI app
  data/
    raw/                source documents
    processed/          chunked/embedded data
  models/               trained classifier artifacts
  tests/                unit + eval tests
```

## 10. Build phases

1. **Design** — scope, requirements, architecture (this document)
2. **Environment & repo scaffold** — project structure, dependencies, git, config
3. **ML query router** — train and evaluate a classifier that routes queries
4. **RAG pipeline** — ingestion, chunking, embeddings, retrieval, grounded generation
5. **Tool-calling layer** — define tool schemas, wire up function-calling
6. **Agent orchestration** — combine router + RAG + tools + memory into a reasoning loop
7. **API + UI** — FastAPI backend, Streamlit frontend
8. **Testing & eval** — unit tests, retrieval eval, LLM-as-judge answer quality, agent trajectory tests, guardrail/red-team checks, load testing
9. **Deployment** — Docker, CI/CD, cloud hosting, observability, monitoring, rollback strategy
10. **Production-readiness review** — final checklist pass before calling it done

## 11. Definition of done

- [ ] Design finalized
- [ ] Repo scaffolded, git initialized
- [x] Classifier trained, evaluated against a held-out test set, integrated
- [x] RAG pipeline answers correctly with accurate citations on a test document set
- [ ] At least one tool call working end-to-end (e.g., web search escalation)
- [x] Agent loop handles multi-step queries and picks the right path via the router
- [x] API + UI running locally
- [ ] Test suite passing; eval harness shows acceptable groundedness/accuracy
- [ ] Deployed to a live URL, containerized, with basic monitoring
- [ ] Final review confirms every requirement above is actually met, not just "built"
