"""LangGraph agent.

        classify ──question──▶ retrieve ─▶ generate ─▶ END
            │
         contact
            ▼
         extract ──no email──▶ ask_email ─▶ END
            │
         has email
            ▼
          draft ─▶ [ HUMAN APPROVAL: interrupt ] ─▶ send_message ─▶ END

Nodes stream UI events through LangGraph's custom stream writer. The send step is guarded by
`interrupt_before`, so nothing is written until a person approves.
"""
from __future__ import annotations

import json
import operator
import os
import re
import time
from typing import Annotated, Any, TypedDict

import httpx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .config import get_settings
from .llm import stream_answer
from .rag import KnowledgeBase
from .tracing import est_tokens, span

EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")
CONTACT_PATTERNS = [
    r"(want|like|love|need|wish|planning)\s+to\s+(hire|interview|contact|talk|speak|meet|reach|schedule|book|offer)",
    r"\b(send|pass|forward|leave)\b.{0,25}\b(message|note)\b",
    r"get in touch",
    r"reach (out|him)",
    r"\b(schedule|book|set up|arrange)\b.{0,15}\b(call|interview|meeting|chat)\b",
    r"contact (him|syed|mohsinain)",
    r"\bhire (him|syed|you)\b",
    r"interview (him|syed)",
    r"we(?:'re| are| have).{0,30}\b(hiring|opening|role|position|vacancy)\b",
]


class State(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    question: str
    intent: str
    hits: list[dict]
    sources: list[dict]
    answer: str
    contact_blob: str
    awaiting_contact: bool
    draft: dict
    approved: bool


def _emit(event: dict) -> None:
    get_stream_writer()(event)


async def _say(text: str, delay: float = 0.0) -> None:
    from .llm import _stream_text

    async for tok in _stream_text(text, delay=delay or 0.01):
        _emit({"type": "token", "text": tok})


def is_contact_intent(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in CONTACT_PATTERNS)


def extract_details(blob: str) -> dict:
    email = EMAIL_RE.search(blob)
    name = re.search(r"(?i:i am|i'm|my name is|this is)\s+([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?)", blob)
    company = re.search(
        r"(?i:\bat|\bfrom|\bwork(?:ing)? (?:at|for)|\bwith)\s+([A-Z][\w&\-]+(?:\s+[A-Z][\w&\-]+){0,2})", blob
    )
    comp = company.group(1) if company else ""
    if comp.lower().startswith(("syed", "mohsinain", "flowstate")):
        comp = ""
    return {"email": email.group(0) if email else "", "name": name.group(1) if name else "", "company": comp}


async def _post_email(rec: dict) -> bool:
    """Email the owner through Resend (https://resend.com). Returns True on success."""
    key = os.getenv("RESEND_API_KEY")
    if not key:
        return False
    sender = os.getenv("EMAIL_FROM", "Talk to Syed <onboarding@resend.dev>")
    body = (
        f"New message via your AI portfolio\n\nFrom: {rec['name']} <{rec['email']}>\n"
        f"Company: {rec['company']}\n\n{rec['message']}\n"
    )
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {key}"},
                json={"from": sender, "to": [rec["to"]], "reply_to": rec["email"],
                      "subject": f"Hiring enquiry from {rec['name']}", "text": body},
            )
        return r.status_code < 300
    except httpx.HTTPError:
        return False


def build_graph(kb: KnowledgeBase):
    cfg = get_settings()

    async def classify(state: State) -> dict:
        msg = state["messages"][-1]["content"]
        contact = is_contact_intent(msg) or (state.get("awaiting_contact") and bool(EMAIL_RE.search(msg)))
        if contact:
            blob = (state.get("contact_blob", "") + " " + msg).strip()
            return {"question": msg, "intent": "contact", "contact_blob": blob}
        return {"question": msg, "intent": "question", "awaiting_contact": False}

    async def retrieve(state: State) -> dict:
        _emit({"type": "status", "text": "Searching the CV…"})
        with span("retrieve", q_tokens=est_tokens(state["question"])) as rec:
            hits = kb.search(state["question"], k=4)
            rec["hits"] = len(hits)
            rec["top_score"] = round(hits[0].score, 3) if hits else 0
        return {"hits": [{"id": h.chunk.id, "title": h.chunk.title, "text": h.chunk.text, "score": h.score} for h in hits]}

    async def generate(state: State) -> dict:
        hits = state.get("hits", [])
        out = ""
        grounded = bool(hits) and hits[0]["score"] >= cfg.min_relevance
        with span("generate", grounded=grounded) as rec:
            if not grounded:
                out = (
                    f"I don't have that in {cfg.owner_name}'s CV. I can pass a message to him if you'd like "
                    f"— just say you'd like to get in touch and share your email."
                )
                await _say(out)
                sources: list[dict] = []
            else:
                async for tok in stream_answer(state["question"], hits, state["messages"][:-1]):
                    out += tok
                    _emit({"type": "token", "text": tok})
                sources = [{"id": h["id"], "title": h["title"], "score": round(h["score"], 2)} for h in hits[:3]]
            rec["out_tokens"] = est_tokens(out)
        _emit({"type": "sources", "sources": sources})
        return {"answer": out, "sources": sources, "messages": [{"role": "assistant", "content": out}]}

    async def extract(state: State) -> dict:
        d = extract_details(state.get("contact_blob", ""))
        return {"draft": d}

    def after_extract(state: State) -> str:
        return "draft" if state["draft"]["email"] else "ask_email"

    async def ask_email(state: State) -> dict:
        txt = (
            f"Happy to pass that on to {cfg.owner_name}. What email address should he reply to? "
            f"You can also tell me your name and company."
        )
        await _say(txt)
        _emit({"type": "sources", "sources": []})
        return {"awaiting_contact": True, "messages": [{"role": "assistant", "content": txt}]}

    async def draft(state: State) -> dict:
        d = state["draft"]
        body = re.sub(r"\s+", " ", state.get("contact_blob", "")).strip()[:600]
        msg = {
            "name": d["name"] or "(not given)",
            "email": d["email"],
            "company": d["company"] or "(not given)",
            "message": body,
            "to": cfg.owner_email,
        }
        txt = "I've drafted this message to Syed. Please check it and approve to send, or cancel."
        await _say(txt)
        _emit({"type": "sources", "sources": []})
        return {"draft": msg, "awaiting_contact": False, "messages": [{"role": "assistant", "content": txt}]}

    async def send_message(state: State) -> dict:
        if state.get("approved"):
            cfg.outbox_file.parent.mkdir(parents=True, exist_ok=True)
            rec = {**state["draft"], "sent_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            with cfg.outbox_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            emailed = await _post_email(rec)
            verb = "sent to" if emailed else "saved for"
            txt = f"Done. Your message is {verb} {cfg.owner_name}, and he can reply to {state['draft']['email']}."
        else:
            txt = "Okay, I've cancelled it. Nothing was sent."
        await _say(txt)
        return {"messages": [{"role": "assistant", "content": txt}], "contact_blob": "", "draft": {}}

    g = StateGraph(State)
    g.add_node("classify", classify)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("extract", extract)
    g.add_node("ask_email", ask_email)
    g.add_node("draft", draft)
    g.add_node("send_message", send_message)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", lambda s: "extract" if s["intent"] == "contact" else "retrieve", ["extract", "retrieve"])
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    g.add_conditional_edges("extract", after_extract, ["draft", "ask_email"])
    g.add_edge("ask_email", END)
    g.add_edge("draft", "send_message")
    g.add_edge("send_message", END)
    return g.compile(checkpointer=MemorySaver(), interrupt_before=["send_message"])
