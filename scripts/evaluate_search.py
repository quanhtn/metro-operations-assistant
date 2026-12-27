"""Compare BM25, hybrid, and hybrid + rerank on data/eval/search_queries.jsonl.

Usage: python -m scripts.evaluate_search   (needs Ollama; about 10 seconds)
"""

import json
import tempfile
import time
from pathlib import Path

from src.config import ROOT, Settings
from src.db import Database
from src.search import FlashReranker, KnowledgeBase, OllamaEmbedder


class BatchedEmbedder:
    """Embeds every test query once, up front, instead of once per setup."""

    def __init__(self, embedder: OllamaEmbedder, queries: list[str]):
        self.name, self._embedder = embedder.name, embedder
        self._vectors = dict(zip(queries, embedder.embed(queries), strict=True))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vectors[t] for t in texts] if texts[0] in self._vectors else self._embedder.embed(texts)


def main() -> None:
    settings = Settings()
    cases = [json.loads(x) for x in (ROOT / "data/eval/search_queries.jsonl").read_text(encoding="utf-8").splitlines()]
    answerable = [c for c in cases if c["expected_doc_id"]]
    unanswerable = [c["query"] for c in cases if not c["expected_doc_id"]]
    live = OllamaEmbedder(settings.embedding_model, settings.ollama_base_url)
    embedder = BatchedEmbedder(live, [c["query"] for c in cases] + ["warm up"])
    start = time.perf_counter()
    for case in cases[:5]:
        live.embed([case["query"]])
    print(f"Embedding one query: {1000 * (time.perf_counter() - start) / 5:.0f} ms (not included below)")
    reranker = FlashReranker(settings.reranker_model)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        db = Database(Path(folder) / "eval.db")
        db.load_dataset()
        KnowledgeBase(db, embedder, None).build_embeddings()
        setups = {"BM25": (None, None), "Embeddings + BM25": (embedder, None),
                  "Embeddings + BM25 + rerank": (embedder, reranker), "BM25 + rerank": (None, reranker)}
        print(f"{len(answerable)} queries\n{'Setup':<28}{'Top 1':>7}{'Returned':>10}{'ms/query':>10}")
        for name, parts in setups.items():
            kb, top1, returned, missed, scores = KnowledgeBase(db, *parts), 0, 0, [], []
            kb.search("warm up", "procedure", 1)
            start = time.perf_counter()
            for case in answerable:
                kind, limit = ("history", 1) if case["expected_doc_id"].startswith("HIST") else ("procedure", 2)
                ids = [d["doc_id"] for d in kb.search(
                    case["query"], kind, limit, lambda e, **d: scores.append(d["scores"]) if e == "rerank" else None)]
                top1 += ids[:1] == [case["expected_doc_id"]]
                returned += case["expected_doc_id"] in ids
                if case["expected_doc_id"] not in ids:
                    missed.append(f"{case['query']!r} -> {ids}, expected {case['expected_doc_id']}")
            elapsed = 1000 * (time.perf_counter() - start) / len(answerable)
            print(f"{name:<28}{top1:>7}{returned:>10}{elapsed:>10.0f}")
            for line in missed:
                print("    missed", line)

            if name == "Embeddings + BM25 + rerank":
                best = [max(x.values()) for x in scores]

        print("\nCan a minimum rerank score detect 'no answer'?")
        print(f"  lowest best score when an answer exists: {min(best):.4f}")
        kb = KnowledgeBase(db, embedder, reranker)
        for query in unanswerable:
            kb.search(query, "procedure", 1, lambda e, **d: print(
                f"  no answer exists: {max(d['scores'].values()):.4f}  {query}") if e == "rerank" else None)


if __name__ == "__main__":
    main()
