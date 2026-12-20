"""Lightweight tracing. Always keeps a local ring buffer (served at /api/traces).
If LANGFUSE_* env vars are set and `langfuse` is installed, `observe` forwards to Langfuse."""
from __future__ import annotations

import os
import time
from collections import deque
from contextlib import contextmanager
from typing import Any

TRACES: deque[dict[str, Any]] = deque(maxlen=200)


def _langfuse_observe():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import observe  # type: ignore

        return observe
    except Exception:
        return None


observe = _langfuse_observe() or (lambda *a, **k: (lambda f: f))


@contextmanager
def span(name: str, **meta: Any):
    start = time.perf_counter()
    rec: dict[str, Any] = {"name": name, "ts": time.time(), **meta}
    try:
        yield rec
        rec["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        rec["status"] = f"error: {e}"
        raise
    finally:
        rec["ms"] = round((time.perf_counter() - start) * 1000, 1)
        TRACES.append(rec)


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)
