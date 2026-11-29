"""
tools_rag.py - Part C: the RAG search tool.

It reuses the knowledge base built in Lab 5 (ChromaDB + qwen3-embedding via Ollama), so run
`python ingest.py` in Lab-05-RAG-Pipeline/app first.
"""
import os
import sys
from pathlib import Path

from langchain_core.tools import tool

# Lab 5's code lives next to this lab's folder:  <repo>/Lab-05-RAG-Pipeline/app
RAG_APP_DIR = Path(os.getenv("RAG_APP_DIR", Path(__file__).resolve().parents[2] / "Lab-05-RAG-Pipeline" / "app"))
MAX_CHARS = 700     # characters of each retrieved chunk that are handed to the LLM


def rag_available():
    """Return (ok, message) for the RAG knowledge base."""
    if not (RAG_APP_DIR / "ingest.py").exists():
        return False, f"Lab 5 code not found at {RAG_APP_DIR}"
    return True, f"Using the Lab 5 knowledge base in {RAG_APP_DIR}"


def _load_rag():
    if str(RAG_APP_DIR) not in sys.path:
        sys.path.insert(0, str(RAG_APP_DIR))
    import ingest
    import rag_pipeline
    return ingest, rag_pipeline


@tool
def search_university_knowledge(query: str) -> str:
    """Search the university documents (handbooks, course notes, policies) for information. Use it for any question about degree programmes, subjects, modules, rules or other university information."""
    ok, message = rag_available()
    if not ok:
        return message
    try:
        ingest, rag_pipeline = _load_rag()
        vs = ingest.get_vectorstore()
        if not ingest.list_indexed(vs):
            return "The university knowledge base is empty. Run ingest.py in Lab 5 first."
        results = rag_pipeline.retrieve(vs, query, k=4)
    except Exception as exc:
        return f"Could not search the knowledge base: {exc}"
    if not results:
        return "No relevant information found in the university documents."
    parts = [f"Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')}\n{doc.page_content[:MAX_CHARS]}"
             for doc, _ in results]
    return "\n\n".join(parts)
