"""
evaluate.py - compare the basic RAG (dense) with BM25, hybrid and hybrid + rerank.

Measures
    Recall@5   share of questions where a correct chunk is among the top 5 results
    MRR        mean reciprocal rank of the first correct chunk (1, 1/2, 1/3 ... within the top 10; 0 if missing)
    Latency    average retrieval time per question in milliseconds
    Answer correctness (optional, --answers)  keyword recall and embedding similarity between the
               generated answer and the reference answer

A retrieved chunk is "correct" when it comes from the question's `source` file and one of its `pages`.

Usage:
    python evaluate.py                                   # retrieval metrics for all four methods
    python evaluate.py --answers --limit 10              # also generate and score answers (slow on a CPU)
    python evaluate.py --questions eval/my_questions.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd

from hybrid_retrieval import METHODS, HybridRetriever, ingest, to_results

HERE = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = HERE / "eval" / "eval_questions.json"
RESULTS_DIR = HERE / "results"
LABELS = {"dense": "Dense (basic RAG)", "bm25": "BM25", "hybrid": "Hybrid (RRF)", "hybrid_rerank": "Hybrid + rerank"}


def load_questions(path):
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in items:
        pages = item.get("pages") or [item.get("page")]
        item["pages"] = [int(p) for p in pages if p is not None]
    return items


def is_relevant(hit, item):
    return hit.source == item["source"] and hit.page in item["pages"]


def first_relevant_rank(hits, item):
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit, item):
            return rank
    return None


def keyword_score(answer, keywords):
    if not keywords:
        return None
    text = answer.lower()
    return sum(1 for k in keywords if k.lower() in text) / len(keywords)


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def evaluate_retrieval(retriever, items, methods, k_recall=5, k_max=10, progress=print):
    # Warm-up: the first call of a method loads models (the Ollama embedding model, the reranker download and
    # loading). That one-off cost must not be counted in the latency of the first question.
    for method in methods:
        retriever.retrieve("warm up query", method, k=3)
    rows = []
    for number, item in enumerate(items, start=1):
        for method in methods:
            hits, ms = retriever.retrieve(item["question"], method, k=k_max)
            rank = first_relevant_rank(hits, item)
            rows.append({"id": item.get("id", number), "question": item["question"], "method": method,
                         "first_correct_rank": rank, "recall_at_5": int(rank is not None and rank <= k_recall),
                         "reciprocal_rank": 1 / rank if rank else 0.0, "retrieval_ms": ms})
        progress(f"  question {number}/{len(items)} done")
    return pd.DataFrame(rows)


def evaluate_answers(retriever, items, methods, k=4, progress=print):
    from rag_pipeline import answer, build_chain
    chain, embedder = build_chain(), ingest.get_embeddings()
    rows = []
    for number, item in enumerate(items, start=1):
        reference = item.get("reference_answer", "")
        for method in methods:
            start = time.perf_counter()
            hits, _ = retriever.retrieve(item["question"], method, k=k)
            text = answer(chain, item["question"], to_results(hits))
            seconds = time.perf_counter() - start
            similarity = None
            if reference:
                a, r = embedder.embed_documents([text, reference])
                similarity = cosine(a, r)
            rows.append({"id": item.get("id", number), "question": item["question"], "method": method,
                         "answer": text, "keyword_score": keyword_score(text, item.get("keywords")),
                         "embedding_similarity": similarity, "total_seconds": seconds})
        progress(f"  answered question {number}/{len(items)}")
    return pd.DataFrame(rows)


def summarise(retrieval, answers=None):
    table = retrieval.groupby("method").agg(recall_at_5=("recall_at_5", "mean"), mrr=("reciprocal_rank", "mean"),
                                            retrieval_ms=("retrieval_ms", "mean"))
    if answers is not None and len(answers):
        table = table.join(answers.groupby("method").agg(
            keyword_score=("keyword_score", "mean"), embedding_similarity=("embedding_similarity", "mean"),
            total_seconds=("total_seconds", "mean")))
    table = table.reindex([m for m in METHODS if m in table.index])
    return table.round(3)


def plot_summary(table, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, so the chart was skipped (pip install matplotlib).")
        return
    names = [LABELS[m] for m in table.index]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.35
    x = range(len(names))
    ax[0].bar([i - width / 2 for i in x], table["recall_at_5"], width, label="Recall@5")
    ax[0].bar([i + width / 2 for i in x], table["mrr"], width, label="MRR")
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels(names, rotation=15); ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Retrieval quality (higher is better)"); ax[0].legend()
    ax[1].bar(names, table["retrieval_ms"], color="#7a7a7a")
    ax[1].set_title("Average retrieval time (ms, lower is better)"); ax[1].tick_params(axis="x", rotation=15)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--answers", action="store_true", help="also generate and score answers (slow)")
    parser.add_argument("--answer-methods", nargs="+", default=["dense", "hybrid_rerank"], choices=METHODS)
    parser.add_argument("--limit", type=int, help="use only the first N questions")
    args = parser.parse_args()

    ok, message = ingest.check_ollama()
    print(message)
    if not ok:
        sys.exit(1)
    if not Path(args.questions).exists():
        print(f"{args.questions} not found. Create it with make_eval_questions.py or by hand (see README).")
        sys.exit(1)

    items = load_questions(args.questions)[: args.limit]
    retriever = HybridRetriever()
    print(f"{len(items)} questions, {len(retriever.chunks)} chunks in the knowledge base")
    RESULTS_DIR.mkdir(exist_ok=True)

    retrieval = evaluate_retrieval(retriever, items, args.methods)
    answers = evaluate_answers(retriever, items, args.answer_methods) if args.answers else None
    if retriever.reranker_error:
        print("WARNING:", retriever.reranker_error)

    retrieval.to_csv(RESULTS_DIR / "retrieval_details.csv", index=False)
    if answers is not None:
        answers.to_csv(RESULTS_DIR / "answers.csv", index=False)
    table = summarise(retrieval, answers)
    table.to_csv(RESULTS_DIR / "summary.csv")
    plot_summary(table, RESULTS_DIR / "summary.png")
    print("\n" + table.to_string())
    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
