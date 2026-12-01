"""
app_advanced.py - the University AI Assistant with a choice of retrieval method.

Pick Dense (the basic RAG), BM25, Hybrid (RRF) or Hybrid + rerank in the sidebar, ask a question and
compare the answers, the sources and the retrieval time. You can still upload PDF / DOCX / TXT files.

    streamlit run app_advanced.py
"""
import re
from pathlib import Path

import streamlit as st

from hybrid_retrieval import METHODS, HybridRetriever, ingest, to_results
from rag_pipeline import answer_stream, build_chain, source_labels

LABELS = {"dense": "Dense (basic RAG)", "bm25": "BM25 keywords", "hybrid": "Hybrid (BM25 + dense, RRF)",
          "hybrid_rerank": "Hybrid + reranker"}

st.set_page_config(page_title="University AI Assistant (advanced RAG)", page_icon="🎓")
st.title("🎓 University AI Assistant")
st.caption("Advanced RAG: hybrid retrieval and reranking")

ok, status = ingest.check_ollama()
if not ok:
    st.error(status)
    st.stop()


@st.cache_resource(show_spinner=False)
def get_retriever():
    return HybridRetriever()


@st.cache_resource(show_spinner=False)
def get_chain():
    return build_chain()


retriever = get_retriever()
indexed = ingest.list_indexed(retriever.vs)

with st.sidebar:
    st.header("Retrieval")
    st.success(status)
    method = st.radio("Retrieval method", METHODS, format_func=LABELS.get, index=METHODS.index("hybrid_rerank"))
    top_k = st.slider("Chunks given to the LLM (top-k)", 1, 10, 4)
    st.subheader("Knowledge base")
    for name, n in indexed.items():
        st.write(f"📄 **{name}**: {n} chunks")
    uploads = st.file_uploader("Upload documents", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if st.button("Add to knowledge base", disabled=not uploads):
        ingest.UPLOAD_DIR.mkdir(exist_ok=True)
        for f in uploads:
            safe = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(f.name).name)
            target = ingest.UPLOAD_DIR / safe
            target.write_bytes(f.getbuffer())
            with st.spinner(f"Indexing {safe} ..."):
                ingest.ingest_file(target, retriever.vs)
        retriever.refresh()          # the BM25 index must include the new chunks
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander(f"Sources ({m['method']}, {m['ms']:.0f} ms retrieval)"):
                for line in m["sources"]:
                    st.markdown(f"- {line}")

question = st.chat_input("Ask your university question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if not indexed:
            reply, sources, ms = "The knowledge base is empty. Upload a document first.", [], 0.0
            st.markdown(reply)
        else:
            hits, ms = retriever.retrieve(question, method, k=top_k)
            if method == "hybrid_rerank" and retriever.reranker_error:
                st.warning(retriever.reranker_error)
            reply = st.write_stream(answer_stream(get_chain(), question, to_results(hits)))
            sources = [f"{h.source}, page {h.page} (score {h.score:.3f}): {h.text[:160].strip()}..." for h in hits]
            with st.expander(f"Sources ({LABELS[method]}, {ms:.0f} ms retrieval)"):
                for line in sources:
                    st.markdown(f"- {line}")
    st.session_state.messages.append({"role": "assistant", "content": reply, "sources": sources,
                                      "method": LABELS[method], "ms": ms})
