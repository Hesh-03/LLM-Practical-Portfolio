"""
make_eval_questions.py - draft an evaluation dataset from your own documents.

For some chunks of every indexed document it asks Llama 3.2 for one question, a short reference answer
and a few keywords, and records which file and page they came from. These are only DRAFTS made by a
small model: open eval/eval_questions.json, then correct the questions and answers, delete bad ones,
and add some questions of your own (especially ones that use exact terms, codes or names).

    python make_eval_questions.py --n 24
"""
import argparse
import json
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from hybrid_retrieval import HybridRetriever, ingest

OUT = Path(__file__).resolve().parent / "eval" / "eval_questions.json"
PROMPT = (
    "You write exam questions. You are given a passage from a document. Write ONE specific question that this "
    "passage answers, a short reference answer (one or two sentences) that uses only facts from the passage, and "
    "2 to 4 keywords taken from the answer. Do not use the words 'passage' or 'text' in the question. "
    'Reply with JSON only: {"question": "...", "reference_answer": "...", "keywords": ["...", "..."]}'
)


def pick_chunks(chunks, total, min_chars=300):
    """Pick chunks spread evenly over every document."""
    by_source = {}
    for c in chunks:
        if len(c.text) >= min_chars:
            by_source.setdefault(c.source, []).append(c)
    per_source = max(1, total // max(1, len(by_source)))
    picked = []
    for source, items in sorted(by_source.items()):
        items.sort(key=lambda c: c.chunk)
        step = max(1, len(items) // per_source)
        picked += items[::step][:per_source]
    return picked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=24, help="how many draft questions to make")
    args = parser.parse_args()
    ok, message = ingest.check_ollama()
    print(message)
    if not ok:
        sys.exit(1)

    retriever = HybridRetriever()
    chunks = pick_chunks(retriever.chunks, args.n)
    llm = ChatOllama(model=ingest.LLM_MODEL, base_url=ingest.OLLAMA_URL, temperature=0, format="json")
    items = []
    for number, chunk in enumerate(chunks, start=1):
        print(f"Drafting question {number}/{len(chunks)} from {chunk.source} page {chunk.page} ...")
        try:
            data = json.loads(llm.invoke([SystemMessage(content=PROMPT), HumanMessage(content=chunk.text[:1500])]).content)
            question, reference = str(data["question"]).strip(), str(data["reference_answer"]).strip()
        except Exception:
            print("   skipped (the model did not return valid JSON)")
            continue
        if len(question) < 10 or not reference:
            continue
        items.append({"id": len(items) + 1, "question": question, "reference_answer": reference,
                      "keywords": [str(k) for k in data.get("keywords", [])][:4],
                      "source": chunk.source, "pages": [chunk.page]})
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(items)} draft questions to {OUT}")
    print("NOW REVIEW THEM: fix wrong questions/answers, check the page numbers, and add your own questions.")


if __name__ == "__main__":
    main()
