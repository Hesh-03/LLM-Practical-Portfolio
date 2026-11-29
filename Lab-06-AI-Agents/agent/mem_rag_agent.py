"""
mem_rag_agent.py - Part C: a RAG-powered agent.

Tools: calculator, search_student_memory (SQLite) and search_university_knowledge (the Lab 5 RAG).
Run `python ingest.py` in Lab-05-RAG-Pipeline/app first so the knowledge base exists.

    python mem_rag_agent.py
"""
from mem_agent import run

if __name__ == "__main__":
    run("RAG-POWERED STUDENT AI AGENT", include_rag=True)
