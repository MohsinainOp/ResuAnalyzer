"""RAG layer: markdown chunking, local hashing embeddings and a Qdrant store.

Runs with an in-process Qdrant (no server) by default; set QDRANT_URL to use a real server.
Embeddings are a deterministic hashed bag-of-words + bigrams model, so the project works
offline and tests are reproducible. Swap `embed()` for an API embedding model in production.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from .config import get_settings

DIM = 4096
COLLECTION = "cv_knowledge"
_STOP = set(
    "a an the and or of to in on for with is are was be as at by it this that he his him she her "
    "they him them what which who how do does did can you your i me my tell about has have had having use used using know knows knew give get got is its if so we our us any some there than then them these those will would could should been being from into out up per via also very much many more most".split()
)


# Tiny synonym map so the offline (lexical) embedder handles everyday recruiter wording.
# With a real embedding model (OpenAI, Gemini, ...) this map is unnecessary.
_SYNONYMS = {
    "study": ["education", "degree", "bachelor"], "studied": ["education", "degree", "bachelor"],
    "university": ["education", "degree"], "college": ["education", "degree"], "school": ["education"],
    "graduate": ["education", "degree"], "degree": ["education", "bachelor"],
    "job": ["experience", "role"], "jobs": ["experience", "role"], "work": ["experience"],
    "worked": ["experience"], "employer": ["experience", "flowstateai"], "company": ["experience", "flowstateai"],
    "career": ["experience"], "background": ["experience", "summary"], "years": ["experience", "python"],
    "built": ["project"], "built.": ["project"], "portfolio": ["project"], "projects": ["project"],
    "tech": ["skills"], "stack": ["skills"], "tools": ["skills"], "technologies": ["skills"],
    "location": ["lahore", "remote"], "where": ["lahore", "remote"], "timezone": ["remote", "lahore"],
    "salary": ["availability"], "available": ["availability", "open", "hire"], "hire": ["availability", "roles"],
    "email": ["contact"], "phone": ["contact"], "reach": ["contact"],
    "agent": ["agentic", "langgraph"], "agents": ["agentic", "langgraph"],
    "database": ["qdrant", "pgvector"], "databases": ["qdrant", "pgvector"],
    "deploy": ["docker", "aws", "railway", "render"], "deployment": ["docker", "aws", "railway", "render"],
    "cloud": ["aws", "railway", "render"], "monitor": ["langfuse", "observability"],
    "monitoring": ["langfuse", "observability"], "tracing": ["langfuse"],
}


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9\+\#\.]+", text.lower())
    words = [w.strip(".") for w in words]
    return [w for w in words if w and w not in _STOP]


def _extras(toks: list[str]) -> list[str]:
    extra: list[str] = []
    for t in toks:
        extra += _SYNONYMS.get(t, [])
    return extra


def _expand(toks: list[str]) -> list[str]:
    return toks + _extras(toks)


def _features(text: str) -> list[tuple[str, float]]:
    base = _tokens(text)
    # unigrams (1.0), bigrams (0.7) and synonym expansions (1.3)
    return [(t, 1.0) for t in base] + [(f"{a}_{b}", 0.7) for a, b in zip(base, base[1:])] + [(t, 1.3) for t in _extras(base)]


def embed(text: str, idf: dict[str, float] | None = None, default_idf: float = 1.0) -> np.ndarray:
    """Hashed TF-IDF embedding over unigrams, bigrams and synonyms, L2-normalised."""
    vec = np.zeros(DIM, dtype=np.float32)
    for f, w in _features(text):
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        vec[h % DIM] += w * (idf.get(f, default_idf) if idf is not None else 1.0)
    n = np.linalg.norm(vec)
    return vec / n if n else vec


@dataclass
class Chunk:
    id: int
    title: str
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


def chunk_markdown(md: str, max_chars: int = 900) -> list[Chunk]:
    """Split on '# ' headings; long sections are split on sentence boundaries."""
    sections = re.split(r"^# ", md, flags=re.M)
    chunks: list[Chunk] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        title, _, body = sec.partition("\n")
        body = body.strip()
        if not body:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", body)
        buf = ""
        for s in sentences:
            if buf and len(buf) + len(s) > max_chars:
                chunks.append(Chunk(len(chunks), title.strip(), buf.strip()))
                buf = ""
            buf += s + " "
        if buf.strip():
            chunks.append(Chunk(len(chunks), title.strip(), buf.strip()))
    return chunks


class KnowledgeBase:
    def __init__(self) -> None:
        cfg = get_settings()
        self.client = QdrantClient(url=cfg.qdrant_url) if cfg.qdrant_url else QdrantClient(":memory:")
        self.chunks: dict[int, Chunk] = {}
        self._next_id = 0
        self._idf: dict[str, float] = {}
        self._sources: dict[int, str] = {}
        self._default_idf = 1.0
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                COLLECTION, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE)
            )

    @staticmethod
    def _doc_text(c: Chunk) -> str:
        return f"{c.title}. {c.title}. {c.text}"

    def _refresh_idf(self) -> None:
        df: dict[str, int] = defaultdict(int)
        for c in self.chunks.values():
            for f in {f for f, _ in _features(self._doc_text(c))}:
                df[f] += 1
        n = len(self.chunks)
        self._idf = {f: math.log((n + 1) / (d + 1)) + 1.0 for f, d in df.items()}
        self._default_idf = math.log(n + 1) + 1.0  # unseen term: treated as maximally rare

    def add_markdown(self, md: str, source: str = "cv") -> int:
        new = chunk_markdown(md)
        for c in new:
            c.id = self._next_id
            self._next_id += 1
            self.chunks[c.id] = c
            self._sources[c.id] = source
        if new:
            self._refresh_idf()  # IDF changes with the corpus, so re-embed everything (tiny corpus)
            self.client.upsert(
                COLLECTION,
                points=[
                    models.PointStruct(
                        id=c.id,
                        vector=embed(self._doc_text(c), self._idf, self._default_idf).tolist(),
                        payload={"title": c.title, "source": self._sources[c.id]},
                    )
                    for c in self.chunks.values()
                ],
            )
        return len(new)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        res = self.client.query_points(COLLECTION, query=embed(query, self._idf, self._default_idf).tolist(), limit=k, with_payload=True)
        return [Hit(self.chunks[p.id], float(p.score)) for p in res.points if p.id in self.chunks]

    def count(self) -> int:
        return len(self.chunks)
