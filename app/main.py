"""FastAPI app: SSE chat streaming, human approval endpoint, health and traces."""
from __future__ import annotations

import io
import json
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ROOT, get_settings
from .graph import build_graph
from .llm import llm_mode
from .rag import KnowledgeBase
from .tracing import TRACES, span


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_settings()
    kb = KnowledgeBase()
    kb.add_markdown(cfg.knowledge_file.read_text(encoding="utf-8"), source="cv")
    app.state.kb = kb
    app.state.graph = build_graph(kb)
    app.state.hits = defaultdict(deque)
    yield


app = FastAPI(title="Talk to Syed: voice AI portfolio agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    thread_id: str | None = None


class ApproveIn(BaseModel):
    thread_id: str
    approved: bool


def _rate_limit(request: Request) -> None:
    limit = get_settings().rate_limit_per_min
    ip = request.client.host if request.client else "unknown"
    q = request.app.state.hits[ip]
    now = time.time()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, "Too many requests. Please wait a minute.")
    q.append(now)


async def _run(graph, payload, thread_id: str) -> AsyncIterator[str]:
    config = {"configurable": {"thread_id": thread_id}}
    yield sse("meta", {"thread_id": thread_id})
    try:
        with span("request"):
            async for ev in graph.astream(payload, config, stream_mode="custom"):
                yield sse(ev["type"], ev)
            state = await graph.aget_state(config)
            if state.next:  # paused before the send step, so a human must approve
                yield sse("approval_required", {"draft": state.values.get("draft", {}), "thread_id": thread_id})
    except Exception as e:  # noqa: BLE001
        yield sse("error", {"message": f"Something went wrong: {type(e).__name__}"})
    yield sse("done", {})


def _stream(gen: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(gen, media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
async def health(request: Request):
    return {"status": "ok", "chunks": request.app.state.kb.count(), "llm": llm_mode(),
            "vector_store": "qdrant-server" if get_settings().qdrant_url else "qdrant-in-process"}


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    _rate_limit(request)
    graph = request.app.state.graph
    thread_id = body.thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    state = await graph.aget_state(config)
    if state.next:  # an approval is pending on this thread

        async def blocked():
            yield sse("meta", {"thread_id": thread_id})
            yield sse("error", {"message": "Please approve or cancel the pending message first."})
            yield sse("done", {})

        return _stream(blocked())
    return _stream(_run(graph, {"messages": [{"role": "user", "content": body.message}]}, thread_id))


@app.post("/api/approve")
async def approve(body: ApproveIn, request: Request):
    _rate_limit(request)
    graph = request.app.state.graph
    config = {"configurable": {"thread_id": body.thread_id}}
    state = await graph.aget_state(config)
    if not state.next:
        raise HTTPException(409, "Nothing is waiting for approval on this thread.")
    await graph.aupdate_state(config, {"approved": body.approved})
    return _stream(_run(graph, None, body.thread_id))


@app.post("/api/ingest")
async def ingest(request: Request, file: UploadFile = File(...), x_admin_token: str | None = Header(default=None)):
    """Add .md/.txt/.pdf to the knowledge base. Disabled unless ADMIN_TOKEN is set."""
    import os

    token = os.getenv("ADMIN_TOKEN")
    if not token:
        raise HTTPException(403, "Ingestion is disabled. Set ADMIN_TOKEN to enable it.")
    if x_admin_token != token:
        raise HTTPException(401, "Bad admin token.")
    raw = await file.read()
    if len(raw) > 5_000_000:
        raise HTTPException(413, "File too large (5 MB max).")
    name = (file.filename or "upload").lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages)
        text = "# " + (file.filename or "PDF") + "\n" + text
    else:
        text = raw.decode("utf-8", errors="ignore")
        if not text.lstrip().startswith("#"):
            text = "# " + (file.filename or "Upload") + "\n" + text
    n = request.app.state.kb.add_markdown(text, source=file.filename or "upload")
    return {"added_chunks": n, "total_chunks": request.app.state.kb.count()}


@app.get("/api/traces")
async def traces():
    return {"traces": list(TRACES)[-50:]}
