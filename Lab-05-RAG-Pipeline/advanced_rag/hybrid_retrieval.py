"""
hybrid_retrieval.py - Group 1: Hybrid Retrieval and Reranking.

Four ways to find the chunks that answer a question:
    dense          the basic RAG from Lab 5: vector (embedding) similarity in ChromaDB
    bm25           keyword search with BM25 (good at exact words, codes and terms)
    hybrid         BM25 + dense results combined with Reciprocal Rank Fusion (RRF)
    hybrid_rerank  hybrid candidates re-scored by a cross-encoder reranker

It reuses the Lab 5 knowledge base (ChromaDB) and code in ../app.
"""
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

APP_DIR = Path(os.getenv("RAG_APP_DIR", Path(__file__).resolve().parents[1] / "app"))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
import ingest  # noqa: E402  (Lab 5: loading, chunking, ChromaDB)

RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
METHODS = ["dense", "bm25", "hybrid", "hybrid_rerank"]
CANDIDATES = 20     # how many results each retriever contributes before fusion / reranking
RRF_K = 60          # the standard RRF constant

STOPWORDS = set("a an the is are was were be been to of in on for and or what how who which that this it at by with "
                "from can do does did as if not but so than then these those there their its into about".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


# ----------------------------------------------------------------------------- BM25
class BM25:
    """Okapi BM25: scores each chunk by how often the query words occur in it, with rare words
    counting more (idf) and long chunks penalised (b)."""

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b, self.docs = k1, b, docs_tokens
        self.n = len(docs_tokens)
        self.avgdl = sum(len(d) for d in docs_tokens) / max(1, self.n)
        self.tf = [Counter(d) for d in docs_tokens]
        df = Counter()
        for d in docs_tokens:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query_tokens):
        out = [0.0] * self.n
        for i, tf in enumerate(self.tf):
            length = len(self.docs[i])
            for t in query_tokens:
                f = tf.get(t, 0)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avgdl))
        return out


def rrf_fuse(rankings, k=RRF_K):
    """Reciprocal Rank Fusion: every list gives each item 1 / (k + rank); the scores are added up.
    An item ranked high by several retrievers beats an item ranked high by only one.
    rankings: list of lists of keys, best first. Returns [(key, score)] best first."""
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class Hit:
    source: str
    page: int
    chunk: int
    text: str
    score: float = 0.0

    @property
    def key(self):
        return (self.source, self.chunk)


# ----------------------------------------------------------------------------- retriever
class HybridRetriever:
    def __init__(self, vs=None, reranker=None):
        self.vs = vs or ingest.get_vectorstore()
        self.reranker = reranker
        self.reranker_error = None
        self.refresh()

    def refresh(self):
        """(Re)build the BM25 index from every chunk currently stored in ChromaDB."""
        data = self.vs.get(include=["documents", "metadatas"])
        self.chunks = [Hit(source=m.get("source", "?"), page=m.get("page", 0), chunk=m.get("chunk", i), text=d)
                       for i, (d, m) in enumerate(zip(data["documents"] or [], data["metadatas"] or []))]
        self.by_key = {h.key: h for h in self.chunks}
        self.bm25 = BM25([tokenize(h.text) for h in self.chunks]) if self.chunks else None

    # ---- the individual retrievers
    def dense_search(self, question, n=CANDIDATES):
        results = self.vs.similarity_search_with_score(question, k=n)
        hits = []
        for doc, distance in results:
            key = (doc.metadata.get("source", "?"), doc.metadata.get("chunk"))
            hit = self.by_key.get(key) or Hit(doc.metadata.get("source", "?"), doc.metadata.get("page", 0),
                                              doc.metadata.get("chunk", -1), doc.page_content)
            hits.append(Hit(hit.source, hit.page, hit.chunk, hit.text, score=-float(distance)))   # higher = better
        return hits

    def bm25_search(self, question, n=CANDIDATES):
        if not self.bm25:
            return []
        scores = self.bm25.scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [Hit(self.chunks[i].source, self.chunks[i].page, self.chunks[i].chunk, self.chunks[i].text, scores[i])
                for i in order if scores[i] > 0]

    def hybrid_search(self, question, n=CANDIDATES):
        dense, sparse = self.dense_search(question, n), self.bm25_search(question, n)
        fused = rrf_fuse([[h.key for h in dense], [h.key for h in sparse]])
        pool = {h.key: h for h in dense + sparse}
        return [Hit(pool[key].source, pool[key].page, pool[key].chunk, pool[key].text, score)
                for key, score in fused if key in pool][:n]

    def _get_reranker(self):
        if self.reranker is None and self.reranker_error is None:
            try:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(RERANK_MODEL)
            except Exception as exc:   # no internet, model missing, ...
                self.reranker_error = f"Reranker unavailable ({exc}); using the hybrid order instead."
        return self.reranker

    def rerank(self, question, hits):
        model = self._get_reranker()
        if model is None or not hits:
            return hits
        scores = model.predict([(question, h.text) for h in hits])
        ranked = sorted(zip(hits, scores), key=lambda pair: float(pair[1]), reverse=True)
        return [Hit(h.source, h.page, h.chunk, h.text, float(s)) for h, s in ranked]

    # ---- one entry point
    def retrieve(self, question, method="hybrid_rerank", k=4):
        """Return (hits, milliseconds). `method` is one of METHODS."""
        if method not in METHODS:
            raise ValueError(f"unknown method {method}; choose from {METHODS}")
        start = time.perf_counter()
        if method == "dense":
            hits = self.dense_search(question, max(k, CANDIDATES))
        elif method == "bm25":
            hits = self.bm25_search(question, max(k, CANDIDATES))
        elif method == "hybrid":
            hits = self.hybrid_search(question)
        else:
            hits = self.rerank(question, self.hybrid_search(question))
        return hits[:k], (time.perf_counter() - start) * 1000


def to_results(hits):
    """Convert hits to the (Document, score) pairs that the Lab 5 prompt code expects."""
    return [(Document(page_content=h.text, metadata={"source": h.source, "page": h.page, "chunk": h.chunk}), h.score)
            for h in hits]
