# Final Reflection

**Module:** PUSL 3205 – Large Language Models and Generative AI

Over six labs I moved from a classical machine-learning classifier to a transformer built from scratch, then to fine-tuning a pretrained model, retrieval-augmented generation (RAG) and finally tool-using AI agents. Each lab fixed a weakness I had seen in the one before, so together they gave me a connected picture of how modern LLM applications are built, and where they fail.

## What I did, lab by lab

| Lab | What I built | What the results showed |
|-----|--------------|-------------------------|
| 1 – Machine learning | A sentiment classifier using Bag-of-Words with Logistic Regression and a linear SVM on 3,000 labelled sentences | The SVM reached 79.5% accuracy (F1 0.80) against 77.7% for Logistic Regression, but both failed on negation ("not bad at all") and sarcasm because word order is ignored. |
| 2 – LLMs in everyday life | CarryOn, a product concept for the "forgetful student" challenge, developed with an LLM as a partner (group activity) | The LLM produced a complete concept and mock-up quickly, but it was only a design: nothing in it had been tested with real students. |
| 3 – Tiny transformer | A GPT-style character-level transformer (818,432 parameters) trained on TinyStories | Validation perplexity fell from 68 (random guessing) to 3.54. The model learned spelling, punctuation and dialogue format, but not meaning. Training length mattered far more than the number of layers or heads. |
| 4 – Fine-tuning | LoRA fine-tuning of Qwen2.5-0.5B-Instruct on 40 questions about an invented shop | Only 1.75% of the parameters were trained and the loss fell from 4.10 to 0.45, but the keyword score rose only from 2/11 to 4/11. The model learned the style of the answers, not the facts, and it still invented answers to questions outside the data. |
| 5 – RAG | A university assistant with Ollama, ChromaDB and Streamlit, with PDF upload | Answers were grounded in the documents and cited by page, and the model refused a question that was not in them. Retrieval still returned irrelevant chunks and listed unrelated sources. |
| 6 – AI agents | Agents with tools (calculator, files, system information), SQLite memory, the Lab 5 RAG as a tool, and Google Calendar | Llama 3.2 3B picked the right tool for all six exercise queries, and memory survived a restart. It failed at converting "tomorrow" into a date, which is why the approval step before creating an event mattered. |

## What I learned

**Representation and context matter.** In Lab 1 the classifier failed exactly where meaning depends on word order. The transformer in Lab 3 uses attention and positional information to avoid that, which showed me why this architecture replaced bag-of-words models. Building it myself (embeddings, masked attention, residual connections, layer normalization) made these ideas concrete instead of abstract.

**Training length and data matter more than I expected.** In Lab 3, going from 2 to 8 epochs cut perplexity from 9.34 to 4.31, while changing layers or heads made little difference. In Lab 4, a low training loss did not mean the model had learned the facts: it still answered a question from its own training data with the wrong number. Looking at the loss alone is not enough, and I have to test the model's answers.

**Hallucination is the central problem, and grounding helps.** The fine-tuned model in Lab 4 confidently made up prices. The RAG system in Lab 5, with a prompt telling it to answer only from retrieved text, gave a refusal for a question it could not answer. Retrieval is not perfect, though: it always returns the top-k chunks even when they are irrelevant, so a similarity threshold or reranking would help. This is what motivates the advanced RAG ideas in the course.

**Agents add capability and risk.** With tools, the same small model could open applications, search files, remember facts and edit a calendar. But it mishandled relative dates, so actions with side effects need safeguards. In Lab 6 I used input checks (no `eval()`), no file overwriting, a limit on tool-loop steps and a yes/no approval before any calendar event is created.

**Evaluation has to be done carefully.** In Labs 4 and 5 I compared models on the same questions, including ones not in the data, and I learned that a simple keyword score is rough and that the answers must be read. I also learned to report results as they are, including the failures, because those were often the most informative.

## Challenges and how I handled them
- **No GPU.** My computer has no NVIDIA GPU, so Labs 3 and 4 ran on the CPU with shortened training (Lab 3 took about 31 minutes, Lab 4 about 5 minutes). I reduced the settings, documented the reduction, and kept the comparisons fair.
- **Environment problems.** I met a bfloat16 error on Google Colab's T4 GPU, a PowerShell script-activation problem, and Python packages that went into the wrong environment. Each time I read the error message, found the cause and fixed it, which taught me to check which environment is active before installing anything.
- **Tooling for real use.** Setting up Ollama, ChromaDB, Streamlit and Google OAuth showed me how many pieces a real LLM application needs, and the importance of keeping credentials and large files out of a public repository.

## My own reflection
**The lab I found hardest, and why:**Lab 6 (AI agents). It had the most parts: Windows apps, SQLite memory, the Lab 5 RAG and Google Calendar. Most of the difficulty was set-up. I installed the libraries in the wrong Python environment at first, and the calendar only worked after I created Google credentials and placed credentials.json in the right folder. The 3B model also got "tomorrow" wrong, which showed me why the approval step is needed.

**The lab I found most interesting, and why:** : Lab 5 (RAG). In Lab 4 the fine-tuned model invented prices. In Lab 5 the model answered from my PDFs, showed the page it used, and said it could not find the answer to a question that was not in the documents. Seeing this myself made grounding much clearer.

**One thing I would do differently:** In Lab 4 I would train for longer. I used only 3 epochs because I had no GPU, and the model was under-trained. I would also add more rephrased questions and some "I don't know" examples. In Lab 5 I would add a similarity threshold so unrelated chunks are not shown as sources.

## How I could use this in future
 An LLM is one part of a system that needs good data, careful testing and safeguards. I could combine the Lab 5 and Lab 6 work into a study assistant that answers from my lecture notes and tracks my deadlines.
