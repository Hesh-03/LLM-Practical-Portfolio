# Advanced RAG – Group 1: Hybrid Retrieval and Reranking

**Module:** PUSL 3205 – Large Language Models and Generative AI
**Lab 5 group activity:** *From Naive RAG to Intelligent University Knowledge Retrieval*
**Group members:** Kurana Liyanage Dona Nethmi Heshala Gunathilaka (10965226)

## 1. Problem and aim
The basic RAG assistant built in Lab 5 finds relevant text with **dense vector retrieval only** (embeddings stored in ChromaDB) and gives the LLM a **fixed top-k**. Dense retrieval is good at meaning but can miss **exact terms** such as course codes (for example `CS303.3`), names or technical words, and the top-k is never double-checked. This group implements and evaluates a better retriever:

1. **BM25** keyword retrieval,
2. **Hybrid retrieval**: BM25 + dense results combined with **Reciprocal Rank Fusion (RRF)**,
3. **Reranking** of the hybrid candidates with a **cross-encoder**,

and compares them with the basic RAG on **Recall@5, MRR, answer correctness and latency**.

## 2. Proposed architecture

```mermaid
flowchart LR
    Q[User question] --> D[Dense retrieval<br/>qwen3-embedding + ChromaDB<br/>top 20]
    Q --> B[BM25 keyword retrieval<br/>top 20]
    D --> F[Reciprocal Rank Fusion<br/>score = sum of 1/(60+rank)]
    B --> F
    F --> R[Cross-encoder reranker<br/>ms-marco-MiniLM-L-6-v2<br/>re-scores the 20 candidates]
    R --> K[Top-k chunks]
    K --> P[Prompt: context + question]
    P --> L[Llama 3.2 3B via Ollama]
    L --> A[Answer + sources]
```

| Component | How it works | Why it helps |
|-----------|--------------|--------------|
| Dense retrieval | Embeds the question and finds the nearest chunk vectors (Lab 5). | Understands meaning and paraphrases. |
| BM25 | Scores chunks by the question's words: rare words count more and long chunks are penalised. Implemented from scratch in `hybrid_retrieval.py`. | Finds exact words, codes and names that embeddings can blur. |
| RRF fusion | Every retriever gives each result `1 / (60 + rank)`; the scores are added. | Needs no score calibration, and results found by both retrievers rise to the top. |
| Cross-encoder reranker | Reads the question and a chunk **together** and scores how well the chunk answers the question. | More accurate than comparing separate embeddings, but slower, so it only re-scores the 20 candidates. |

## 3. Files

| File | Purpose |
|------|---------|
| [`hybrid_retrieval.py`](hybrid_retrieval.py) | BM25, RRF, reranking and the `HybridRetriever` with four methods (`dense`, `bm25`, `hybrid`, `hybrid_rerank`). |
| [`evaluate.py`](evaluate.py) | Computes Recall@5, MRR, latency and (optionally) answer correctness for the methods. |
| [`make_eval_questions.py`](make_eval_questions.py) | Drafts an evaluation dataset from the indexed documents (to be reviewed by hand). |
| [`app_advanced.py`](app_advanced.py) | The chat application with a retrieval-method selector, source display and retrieval time. |
| [`eval/eval_questions.json`](eval/eval_questions.json) | The evaluation dataset. |
| [`results/`](results/) | `summary.csv`, `summary.png`, `retrieval_details.csv`, `answers.csv`. |

The code reuses the Lab 5 knowledge base and functions in [`../app`](../app).

## 4. Setup and how to run

```powershell
cd Lab-05-RAG-Pipeline\advanced_rag
..\app\rag_env\Scripts\Activate.ps1
pip install matplotlib

python make_eval_questions.py --n 24          # 1. draft questions from your documents (then review them by hand)
python evaluate.py                            # 2. retrieval metrics for the four methods
python evaluate.py --answers --limit 8        # 3. also generate and score answers (slow on a CPU)
streamlit run app_advanced.py                 # 4. the application: compare the methods live
```

The reranker model (`cross-encoder/ms-marco-MiniLM-L-6-v2`, about 90 MB) is downloaded from Hugging Face the first time it is used. If it cannot be loaded, the application and the evaluation continue with the hybrid order and print a warning.

## 5. Evaluation method

**Dataset** ([`eval/eval_questions.json`](eval/eval_questions.json)): 22 questions spanning three indexed PDFs (`Hypothesis Testing (1).pdf`, `L1. Introduction to Computer Science _1_.pdf`, and `seminal paper.pdf` — *Attention Is All You Need*, 120 chunks total). The questions and reference answers were first drafted by `make_eval_questions.py` (Llama 3.2) and then reviewed and corrected by hand: 2 bibliography-only questions were removed, and 5 questions were edited to fix exponent formatting (`2^n`, positional encoding formulas), factual inversions (softmax gradient saturation and single-head vs. 8-head BLEU impact), and exact technical keywords (`BLEU`, `KDD`, `PE`, `x/g`). Each entry contains:

```json
{
  "id": 1,
  "question": "What is a null hypothesis?",
  "reference_answer": "The statement that there is no difference or effect.",
  "keywords": ["no difference", "hypothesis"],
  "source": "Hypothesis Testing (1).pdf",
  "pages": [3]
}
```

**Metrics** (computed by [`evaluate.py`](evaluate.py)):

| Metric | Definition |
|--------|------------|
| Recall@5 | Share of questions with at least one correct chunk in the top 5. A chunk is correct if it comes from the question's `source` file and one of its `pages`. |
| MRR | Mean of 1/rank of the first correct chunk (within the top 10; 0 if there is none). |
| Latency | Average time to retrieve the results for one question, in milliseconds (measured on the CPU, one run). Every method is run once as a warm-up first, so loading the models is not counted. |
| Answer correctness | For the generated answers (top-4 chunks, evaluated on the first 8 questions): the share of the question's `keywords` found in the answer, and the cosine similarity between the answer and the reference answer using the Qwen3 embedding model. |

**Compared methods:** dense (the basic RAG from Lab 5), BM25, hybrid (RRF) and hybrid + rerank. Answers were generated only for dense and hybrid + rerank (8-question subset) because generation is slow on a CPU.

## 6. Results

> Retrieval metrics from `results/summary.csv` (22 questions); answer metrics from the 8-question `--answers` run.

| Method | Recall@5 | MRR | Retrieval time (ms) | Keyword score | Embedding similarity | Time per answer (s) |
|--------|---------:|----:|--------------------:|--------------:|---------------------:|--------------------:|
| Dense (basic RAG) | 1.000 | 0.902 | 269.835 | 1.000 | 0.776 | 25.158 |
| BM25 | 1.000 | 0.902 | 0.406 | – | – | – |
| Hybrid (RRF) | 1.000 | 0.941 | 160.916 | – | – | – |
| Hybrid + rerank | 0.955 | 0.916 | 1180.399 | 1.000 | 0.789 | 19.872 |

![Results](results/summary.png)

**Example where the methods differ** (from `results/retrieval_details.csv`):
- **Question 9** (*"What is one of the topics listed that deals with the study of numerical methods for finding roots of equations?"*): **Dense** placed the correct chunk (`L1. Introduction to Computer Science _1_.pdf`, page 2) at **rank 4**, whereas **BM25**, **Hybrid (RRF)**, and **Hybrid + rerank** all placed it at **rank 1**. Because the query contains distinctive technical terms (`numerical`, `roots`, `equations`), exact lexical matching surfaced the target slide immediately and RRF promoted it to the top.
- **Question 17** (*"What is the primary mechanism used in the proposed Transformer network architecture?"*): **Dense** and **Hybrid (RRF)** ranked the target chunk (`seminal paper.pdf`, page 1) at **rank 1**, while **Hybrid + rerank** demoted it to **rank 7** (accounting for the single Recall@5 miss). The general-purpose MS MARCO cross-encoder favored later sections that discuss attention mechanics in greater detail over the concise abstract/introduction on page 1.

![Application with the method selector](screenshots/app-advanced.png)

## 7. Findings
1. **Hybrid (RRF) achieved the best overall retrieval accuracy:** Combining dense embeddings with BM25 via Reciprocal Rank Fusion preserved **1.000 Recall@5** across all 22 questions while lifting **MRR from 0.902 (dense and BM25 individually) to 0.941**. When dense retrieval ranked exact-term slides lower (such as Question 9 at rank 4 and Question 18 at rank 3), BM25's rank-1 match pulled the right chunk to the top.
2. **Cross-encoder reranking added high CPU latency without beating RRF:** `ms-marco-MiniLM-L-6-v2` improved MRR over standalone dense retrieval (**0.916 vs. 0.902**) and helped on specific multi-word questions (lifting Question 18 from rank 3 to rank 1), but increased average retrieval latency to **1,180.4 ms**—more than **7× slower than Hybrid (RRF) at 160.9 ms** and **~2,900× slower than BM25 at 0.41 ms**—while dropping Recall@5 slightly to **0.955** due to domain mismatch on academic paper structure (Question 17). *(Note: Dense's 269.8 ms mean reflects a single 2,130 ms Ollama embedding spike on Question 1; its median was 195.7 ms.)*
3. **Downstream answer quality remained stable across methods:** On the 8-question answer benchmark, both Dense and Hybrid + rerank achieved **1.000 keyword recall**, with Hybrid + rerank showing a slight gain in semantic alignment (**0.789 vs. 0.776** embedding similarity). Because retrieval already placed the ground-truth page within the top-4 context window for both methods, answer quality was bounded primarily by the 3B parameter generator (`llama3.2:3b`) rather than retrieval gaps.
4. **Best choice for a university assistant:** **Hybrid (RRF) without cross-encoder reranking** is the strongest production choice on CPU hardware. It delivers the highest MRR (**0.941**) and perfect Recall@5 (**1.000**) with sub-200 ms retrieval latency, seamlessly handling both exact module/technical keywords and paraphrased conceptual queries without the ~1.2-second reranking overhead.

## 8. Limitations
- The evaluation set is small and was partly drafted by a small LLM, so reference answers can be imperfect even after review. Results from a few dozen questions are indicative, not definitive.
- Relevance is judged at the level of a **page**: a different page that also answers the question counts as a miss, which can underestimate every method.
- Embedding similarity between an answer and a reference is only a proxy for correctness, and the keyword score is strict about wording.
- Latency was measured once on a CPU, so it varies with the computer and what else is running.
- The cross-encoder is a general English model, not tuned for university documents, and the whole system depends on the quality of the PDF text extraction (slide decks give short, noisy chunks).
- For a fair comparison every method retrieves the same pool of 20 candidates (the basic RAG normally retrieves only 4), so the latency of the dense method is slightly higher than in Lab 5.
- The system still uses fixed-size chunking and a fixed top-k, which this activity did not change.

## 9. Conclusion
Extending the Lab 5 RAG pipeline with BM25 lexical search and Reciprocal Rank Fusion improved Mean Reciprocal Rank from **0.902 to 0.941** while maintaining **100% Recall@5** and ~161 ms retrieval latency on CPU. While cross-encoder reranking refined rankings on select queries and slightly boosted answer embedding similarity (0.789 vs. 0.776), its ~1.18 s CPU latency and occasional demotion of introductory paper sections make **Hybrid (RRF)** the optimal balance of accuracy, speed, and system simplicity for a university knowledge assistant.

## 10. Live demonstration plan
1. Start `streamlit run app_advanced.py` and show the indexed documents in the sidebar.
2. Ask a question that uses an **exact term or code** with **Dense**, then with **Hybrid + reranker**, and compare the sources and the retrieval time.
3. Ask a **paraphrased** question and show that hybrid retrieval does not lose the semantic match.
4. Upload a new PDF and ask about it (the keyword index is updated automatically).
5. Show `results/summary.png` and explain the trade-off.