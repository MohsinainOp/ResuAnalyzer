# Talk to Syed: a voice AI agent that answers recruiters

> **Ask my CV anything, out loud.** A portfolio you can talk to: it answers from my real experience with
> cited sources, refuses to guess, and can pass a message to me, **but only after you approve it**.
>
> Built with **LangGraph** (stateful agent + human approval gate), **Qdrant** RAG, **FastAPI** SSE streaming,
> an **MCP** server, tracing, Docker and CI. Runs offline with no API key; add one for fluent answers.
>
> **Live demo:** _add your deployed URL here_ · **Deploy guide:** [DEPLOY.md](DEPLOY.md)

A talking portfolio. Recruiters speak (or type) to an AI assistant that answers questions about
Syed Mohsinain Ali's experience **using only his CV as ground truth**, and can pass a message to him
**only after a human approves it**.

It is also the proof of the skills on the CV: LangGraph, MCP, RAG on Qdrant, FastAPI streaming,
human-in-the-loop approvals, observability, Docker and tests, in one small, readable codebase.

```
Browser (mic + speakers, Web Speech API)
   │  POST /api/chat  ── Server-Sent Events (token, sources, status, approval_required) ──▶
   ▼
FastAPI ──▶ LangGraph agent (checkpointed per thread)
              classify ─┬─ question ─▶ retrieve (Qdrant) ─▶ generate (LLM or offline) ─▶ END
                        └─ contact ──▶ extract ─▶ draft ─▶ ⏸ HUMAN APPROVAL ─▶ send_message ─▶ END
                                         │ no email ─▶ ask_email
POST /api/approve resumes the paused graph.  /api/traces shows latency + scores.  mcp_server.py exposes the same CV search as MCP tools.
```

## Run it (60 seconds, no API key needed)

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://localhost:8000  (Chrome or Edge for voice input)
```

With **no API key** the assistant runs in *offline mode*: real retrieval from an in-process Qdrant,
and answers are assembled from the best-matching CV sentences. Add a key for fluent LLM answers:

```bash
cp .env.example .env     # set LLM_API_KEY (OpenRouter / OpenAI-compatible) and LLM_MODEL
```

Docker with a real Qdrant server: `docker compose up --build`.
Tests: `pytest -q` (18 tests: retrieval accuracy eval, grounding, approval gate, cancel, injection, ingest lock).

## What makes it production-minded

| Concern | How it is handled |
|---|---|
| Hallucination | Answers must come from retrieved CV chunks. If the top score is below `MIN_RELEVANCE`, the agent says it doesn't know and offers to pass a message instead of guessing. Sources are returned with every answer. |
| Human in the loop | The graph is compiled with `interrupt_before=["send_message"]`. Nothing is written until `/api/approve` is called with `approved: true`. Tested: cancel writes nothing, a new chat message while approval is pending is blocked. |
| Prompt injection | System prompt tells the model to ignore instructions inside context or user text. Side effects can't be triggered by text alone because they sit behind the approval gate. |
| Abuse and cost | Per-IP rate limit, 1000-char input cap, 600-char message cap, `/api/ingest` disabled unless `ADMIN_TOKEN` is set. |
| Streaming | LangGraph custom stream writer → SSE → incremental rendering and spoken reply. |
| Observability | Local span ring buffer at `/api/traces` (latency, hits, top score, token estimates). Set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` and `pip install langfuse` to forward spans with `observe`. |
| Provider independence | Any OpenAI-compatible endpoint (OpenRouter, OpenAI, local). Falls back to offline mode on provider errors. |
| MCP | `python mcp_server.py` serves `search_cv` and `contact_details` to any MCP client. |

## Make it yours (do this before you post it)

1. Edit `data/cv_knowledge.md` so every fact is true. It is the only source the bot may use.
2. Add `LLM_API_KEY` for better answers. Deploy (Render, Railway or Fly) from the Dockerfile and put the URL on your CV, LinkedIn and X.
3. Replace the offline synonym-based embedder in `app/rag.py::embed` with a real embedding model if you want better semantic recall. The Qdrant code does not change.
4. Add a screen recording (30 seconds: ask a question by voice, then hire flow with approval) to the top of this README.

## 2-minute interview demo script

1. "Ask it something by voice." (streaming + sources)
2. "Ask something off-topic." (it refuses instead of hallucinating)
3. "Say *I want to hire Syed*." (agent asks for email, drafts a message, **pauses for approval**)
4. Open `/api/traces` and `app/graph.py`: "This is the LangGraph state machine; the approval is an `interrupt_before`."

## Known limits (be upfront about these in interviews)

- Voice input uses the browser Web Speech API (Chrome/Edge/Safari); not available in Firefox.
- Offline mode quotes CV sentences, so it is less fluent than an LLM. It exists so the demo never breaks.
- Approved messages are emailed through Resend when `RESEND_API_KEY` is set (the live Resend call is untested here; the logic is covered with a mocked sender). Otherwise they are saved to `outbox/messages.jsonl`.
- Memory checkpointer is in-process; use a Postgres/Redis checkpointer for multiple workers.
