"""Local sentence embeddings (BGE-small via ONNX/fastembed) and an in-memory vector index."""
from __future__ import annotations

import threading

import numpy as np

from .config import settings

_model = None
_lock = threading.Lock()
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # BGE convention


def model():
    global _model
    with _lock:
        if _model is None:
            import os

            from fastembed import TextEmbedding
            _model = TextEmbedding(settings.embed_model,
                                   cache_dir=os.environ.get("FASTEMBED_CACHE_PATH") or None)
    return _model


def job_text(title: str, department: str | None, skills: str | None, desc: str) -> str:
    # Embed title + department + extracted skills, not the description body.
    # Measured in eval/EMBED_ABLATION.md: adding 450 chars of description made hybrid
    # retrieval slightly worse (nDCG@10 0.781 vs 0.799) and embedding much slower; title-only
    # scored 0.819 but that eval's relevance rule is title-based (biased toward it), and
    # title-only text cannot match skill queries like "Python + Postgres".
    # BM25 still indexes the full description, so body terms are not lost.
    return f"{title}. {department or ''}. Skills: {skills or ''}"


def embed_docs(texts: list[str], batch: int = 64) -> np.ndarray:
    vecs = np.array(list(model().embed(texts, batch_size=batch)), dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-9)


def embed_query(q: str) -> np.ndarray:
    v = np.array(list(model().embed([QUERY_PREFIX + q])), dtype=np.float32)[0]
    return v / max(np.linalg.norm(v), 1e-9)


class VectorIndex:
    """Dense matrix of open-job embeddings; rebuilt after each refresh (fits in RAM)."""

    def __init__(self):
        self.ids = np.zeros(0, dtype=np.int64)
        self.mat = np.zeros((0, 384), dtype=np.float32)
        self.pos: dict[int, int] = {}

    def load(self, con) -> None:
        rows = con.execute("SELECT id, embedding FROM jobs WHERE closed_at IS NULL "
                           "AND embedding IS NOT NULL").fetchall()
        if not rows:
            return
        ids = np.array([r["id"] for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        self.ids, self.mat = ids, mat
        self.pos = {int(i): k for k, i in enumerate(ids)}

    def search(self, qv: np.ndarray, allowed: np.ndarray | None, k: int) -> list[tuple[int, float]]:
        if len(self.ids) == 0:
            return []
        if allowed is not None:
            rows = np.array([self.pos[i] for i in allowed if i in self.pos], dtype=np.int64)
            if len(rows) == 0:
                return []
            sims = self.mat[rows] @ qv
            order = np.argsort(-sims)[:k]
            return [(int(self.ids[rows[o]]), float(sims[o])) for o in order]
        sims = self.mat @ qv
        order = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        order = order[np.argsort(-sims[order])]
        return [(int(self.ids[o]), float(sims[o])) for o in order]


vector_index = VectorIndex()
