"""Hybrid knowledge search: BM25 + embeddings, merged and then reranked.

If the embedding model or the reranker fails, search continues without it and the
fallback is recorded in the trace.
"""

import re
import shutil
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import ROOT
from .db import Database

Record = Callable[..., None]
CANDIDATES = 10
DOCUMENT_ID = re.compile(r"\b([a-z]{3})[-\s]?(\d{2})\b", re.I)
RRF_K = 60  # standard constant for reciprocal rank fusion
STOPWORDS = set("a an and are at be by do does for from how i in is it of on or that the to was what when with".split())


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def fts_query(terms: list[str], operator: str) -> str:
    """Quote every term, so user text can never be read as FTS5 syntax."""
    return f" {operator} ".join(f'"{t}"' for t in terms)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class OllamaEmbedder:
    def __init__(self, model: str, base_url: str, timeout: float = 60):
        from langchain_ollama import OllamaEmbeddings

        self.name = model
        self._client = OllamaEmbeddings(model=model, base_url=base_url, client_kwargs={"timeout": timeout})

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)


class FlashReranker:
    """Small cross-encoder on the CPU. The model (about 20 MB) downloads on first use."""

    def __init__(self, model: str, cache: Path = ROOT / ".cache"):
        self.model, self.cache = model, cache
        self._ranker, self._lock = None, threading.Lock()

    def load(self):
        """Load once. Two downloads at the same time would damage each other."""
        if not self._lock.acquire(timeout=60):
            raise TimeoutError("the reranker is still loading")
        try:
            if self._ranker is None:
                try:
                    self._ranker = self._open()
                except Exception:  # an interrupted download leaves a folder that never works
                    shutil.rmtree(self.cache / self.model, ignore_errors=True)
                    self._ranker = self._open()
            return self._ranker
        finally:
            self._lock.release()

    def _open(self):
        from flashrank import Ranker

        return Ranker(self.model, cache_dir=str(self.cache), log_level="WARNING")

    def score(self, query: str, texts: list[str]) -> list[float]:
        from flashrank import RerankRequest

        ranked = self.load().rerank(RerankRequest(query, [{"id": i, "text": t} for i, t in enumerate(texts)]))
        scores = {r["id"]: float(r["score"]) for r in ranked}
        return [scores[i] for i in range(len(texts))]


class KnowledgeBase:
    def __init__(self, db: Database, embedder: Embedder | None, reranker: Reranker | None):
        self.db, self.embedder, self.reranker = db, embedder, reranker
        self._building = threading.Lock()

    def build_embeddings(self) -> int:
        """Embed documents that have no vector from the current model. Returns how many."""
        with self._building:
            with self.db.connect() as db:
                rows = db.execute("SELECT doc_id, title, content FROM kb_documents "
                                  "WHERE embedding IS NULL OR embedding_model IS NOT ?", (self.embedder.name,)).fetchall()
            if rows:
                vectors = self.embedder.embed([f"{r['title']}\n{r['content']}" for r in rows])
                with self.db.connect() as db:
                    db.executemany("UPDATE kb_documents SET embedding=?, embedding_model=? WHERE doc_id=?", [
                        (np.asarray(v, np.float32).tobytes(), self.embedder.name, r["doc_id"])
                        for v, r in zip(vectors, rows, strict=True)])
            return len(rows)

    def search(self, query: str, kind: str, limit: int, record: Record = lambda *a, **k: None,
               keywords_only: bool = False) -> list[dict]:
        rankings = {"bm25": self._bm25(query, kind)}
        if self.embedder and not keywords_only:
            try:
                self.build_embeddings()  # does nothing unless Ollama was down earlier or a text changed
                rankings["embedding"] = self._nearest(query, kind)
            except Exception as error:  # any embedding failure: BM25 still works
                record("fallback", component="embedding", error=repr(error))

        fused: dict[str, float] = {}
        for ranking in rankings.values():
            for rank, doc_id in enumerate(ranking, 1):
                fused[doc_id] = fused.get(doc_id, 0) + 1 / (RRF_K + rank)
        order = sorted(fused, key=fused.get, reverse=True)[:CANDIDATES]
        if not order:
            record("search", document_kind=kind, query=query, rankings=rankings, returned=[])
            return []

        with self.db.connect() as db:
            rows = {r["doc_id"]: dict(r) for r in db.execute(
                f"SELECT doc_id, title, content, source FROM kb_documents WHERE doc_id IN ({','.join('?' * len(order))})",
                order)}
        documents = [rows[d] for d in order]
        if self.reranker and not keywords_only:
            try:
                scores = self.reranker.score(query, [f"{d['title']}\n{d['content']}" for d in documents])
                scored = sorted(zip(scores, documents, strict=True), key=lambda pair: pair[0], reverse=True)
                record("rerank", document_kind=kind, scores={d["doc_id"]: round(s, 4) for s, d in scored})
                documents = [d for _, d in scored]
            except Exception as error:  # keep the merged order
                record("fallback", component="reranker", error=repr(error))
        documents = documents[:limit]
        record("search", document_kind=kind, query=query, rankings=rankings, returned=[d["doc_id"] for d in documents])
        return documents

    def _bm25(self, query: str, kind: str) -> list[str]:
        terms = words(query)
        if not terms:
            return []
        with self.db.connect() as db:
            return [r[0] for r in db.execute(
                "SELECT doc_id FROM kb_fts WHERE kb_fts MATCH ? AND kind=? ORDER BY bm25(kb_fts, 0, 0, 3, 1) LIMIT ?",
                (fts_query(terms, "OR"), kind, CANDIDATES))]

    def _nearest(self, query: str, kind: str) -> list[str]:
        with self.db.connect() as db:
            rows = db.execute("SELECT doc_id, embedding FROM kb_documents WHERE kind=? AND embedding_model=? "
                              "AND embedding IS NOT NULL",
                              (kind, self.embedder.name)).fetchall()
        if not rows:
            raise RuntimeError("no saved embeddings for the current model")
        target = np.asarray(self.embedder.embed([query])[0], np.float32)
        matrix = np.stack([np.frombuffer(r["embedding"], np.float32) for r in rows])
        similarity = matrix @ target / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(target))
        return [rows[i]["doc_id"] for i in np.argsort(-similarity)[:CANDIDATES]]


def named_documents(db: sqlite3.Connection, query: str) -> list[dict]:
    """Documents that the query names by ID, such as 'PSD-03 severity' or 'psd 03'. These need no search."""
    ids = [f"{letters}-{digits}".upper() for letters, digits in DOCUMENT_ID.findall(query)] + [query.strip().upper()]
    return [dict(r) for r in db.execute(
        f"SELECT doc_id, kind, title, content, source FROM kb_documents WHERE doc_id IN ({','.join('?' * len(ids))})", ids)]
