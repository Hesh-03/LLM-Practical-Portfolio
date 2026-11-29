# Lab 06: Building a Tool-Using AI Agent with Ollama

**Module:** PUSL 3205 – Large Language Models and Generative AI
**Code:** [`agent/`](agent/)
**Scope:** Parts A–D of the lab sheet (as confirmed by the lecturer), including the multi-tool exercise. Part E (n8n) and the final exercise were not required.

## Laboratory Session
Lab 06 – Building a Tool-Using AI Agent with Ollama

## Objective
Build AI agents that use a local LLM (Llama 3.2 3B via Ollama) together with tools: first a calculator agent that drives the Windows Calculator, then an agent with several desktop tools, then an agent with memory (SQLite), a RAG-powered agent that reuses the Lab 5 knowledge base, and finally an agent that reads and writes Google Calendar.

## Tasks and Implementation

### How an agent works

```mermaid
flowchart TD
    U[User request] --> M[Messages: system prompt<br/>+ memory + request]
    M --> L[LLM with tools attached<br/>Llama 3.2 3B]
    L -->|asks for a tool| T[Run the tool<br/>calculator, files, memory, RAG, calendar]
    T -->|tool result added to the messages| L
    L -->|normal text answer| A[Answer to the user]
```

The loop is in [`agent_core.py`](agent/agent_core.py): the LLM is called with the list of tools; if it answers with a tool call the tool is run and its result is added to the conversation; this repeats until the LLM gives a normal answer. A limit of 5 steps and a repeated-call check stop endless loops, and a failing tool returns an error message to the model instead of crashing the agent.

### What was built for each part

| Part | Script | Tools |
|------|--------|-------|
| A – Calculator agent | [`calculator_agent.py --tools calculator`](agent/calculator_agent.py) | `open_calculator` (opens Windows Calculator and types the expression with PyAutoGUI) |
| Exercise – more tools | [`calculator_agent.py`](agent/calculator_agent.py) | + `get_current_datetime`, `open_notepad_and_write`, `find_files`, `create_text_file`, `get_system_info` |
| B – Memory | [`mem_agent.py`](agent/mem_agent.py) | `calculator`, `search_student_memory` |
| C – RAG agent | [`mem_rag_agent.py`](agent/mem_rag_agent.py) | + `search_university_knowledge` (the Lab 5 ChromaDB knowledge base) |
| D – Google Calendar | [`calendar_agent.py`](agent/calendar_agent.py) | + `check_schedule`, `create_calendar_event` |

Supporting files: [`tools_basic.py`](agent/tools_basic.py), [`memory_store.py`](agent/memory_store.py), [`tools_rag.py`](agent/tools_rag.py), [`tools_calendar.py`](agent/tools_calendar.py).

### Memory design (Part B)

| Memory | What it stores | Where |
|--------|----------------|-------|
| Short-term | the last 10 turns of the conversation | a Python list (lost when the program ends) |
| Long-term | facts the user states about themselves (name, course, interests, location) | an SQLite database (`agent_memory.db`), kept between runs |
| Working | the tool used last and its result | a dictionary, passed to the model in the system prompt |

Facts are detected in the user's statements (never in questions) using simple patterns, with the LLM as a back-up. A fact suggested by the LLM is only saved if it shares words with what the user actually said, which blocks made-up memories. The agent reads memory through the `search_student_memory` tool. `python mem_agent.py --no-memory` switches all memory off, to compare the two behaviours. While chatting, `/memory` lists the stored facts and `/forget` deletes them.

### Safety measures built into the tools
- The calculator never uses `eval()`: expressions are parsed and only numbers and arithmetic operators are allowed.
- `create_text_file` never overwrites an existing file and refuses system folders.
- `create_calendar_event` asks the user to approve (yes/no) before creating anything, and refuses times in the past.
- Google credentials (`credentials.json`, `token.json`) and the memory database are in `.gitignore`.

### How to run

```powershell
cd Lab-06-AI-Agents\agent
..\..\Lab-05-RAG-Pipeline\app\rag_env\Scripts\Activate.ps1      # reuse the Lab 5 environment
pip install langchain langchain-ollama pyautogui pygetwindow google-api-python-client google-auth-oauthlib google-auth-httplib2

ollama list                                    # llama3.2:3b must be listed
python calculator_agent.py --tools calculator  # Part A
python calculator_agent.py                     # exercise: all desktop tools
python mem_agent.py                            # Part B: memory
python mem_rag_agent.py                        # Part C: needs the Lab 5 knowledge base (python ingest.py in Lab 5)
python calendar_agent.py                       # Part D: needs Google credentials (below)
```

### Google Calendar setup (Part D)
1. In the Google Cloud Console create a project (for example "University AI assistant").
2. Open **APIs & Services → Library**, search for **Google Calendar API** and click **Enable**.
3. Configure the **OAuth consent screen / Google Auth Platform**: app name, your email, audience **External**, and add your own Gmail address as a **test user**.
4. Under **Credentials → Create credentials → OAuth client ID**, choose **Desktop app**, create it and **download the JSON file**.
5. Save the file as `credentials.json` inside `Lab-06-AI-Agents/agent/` (it is in `.gitignore`).
6. Run `python calendar_agent.py`. The first time, a browser window asks you to sign in and allow access (if Google warns the app is unverified, choose **Advanced → Continue**, because it is your own test app). A `token.json` file is then created so you are not asked again.

Never push `credentials.json` or `token.json` to GitHub, and never share the client secret.

## Results and Evidence

### Part A – Calculator agent
Request: `"perform 7*4"`. The agent chose the `open_calculator` tool, and Windows Calculator opened, typed `7*4`, and displayed `28`.

![Calculator agent](screenshots/part-a-calculator-agent.png)

### Exercise – multiple tools
The six test queries from the lab sheet (using `C:\Users\hesha\Downloads` as the local directory):

| # | Query | Tool chosen | Result | Worked? |
|---|-------|-------------|--------|---------|
| 1 | Calculate 25 × 4 | `open_calculator` | Entered `25*4` into Windows Calculator; returned `100` | Yes |
| 2 | What is the date today? | `get_current_datetime` | Sunday, 29 November 2026, 10:35 PM (Sri Lanka Standard Time) | Yes |
| 3 | Open Notepad and write Hello Students | `open_notepad_and_write` | Opened Notepad and typed `Hello Students` | Yes |
| 4 | Find all PDF files in `C:\Users\hesha\Downloads` | `find_files` | Found 215 matching `.pdf` files in `C:\Users\hesha\Downloads` | Yes |
| 5 | Create a file called test.txt in `C:\Users\hesha\Downloads` with Hello World | `create_text_file` | Created `C:\Users\hesha\Downloads\test.txt` with 11 characters | Yes |
| 6 | Show my computer specifications | `get_system_info` | Windows 11 (10.0.26300), AMD64, 8 logical CPU cores, 15.7 GB RAM, Python 3.12.4 | Yes |

![Exercise queries 1-3](screenshots/exercise-1-3.png)
![Exercise queries 4-6](screenshots/exercise-4-6.png)

### Part B – Agent with memory

| Step | Without memory (`--no-memory`) | With memory |
|------|-------------------------------|-------------|
| "My name is Alex." | Did not save the name (`--no-memory` disabled all memory). | Detected and saved to SQLite (`[SAVED] The user's name is Alex`); replied `"What's your course, Alex?"` |
| "What is my name?" | Called `search_student_memory` (returned nothing) and replied `"I don't know your name yet. Can you please tell me your name?"` | Called `search_student_memory` (found `The user's name is Alex`) and replied `"You're Alex. What's your course, Alex?"` |
| Restart the program, then "What is my name?" | Still did not know the name (no persistent storage). | Loaded `agent_memory.db`, called `search_student_memory`, and replied `"You are Alex."` |

![Agent without memory](screenshots/part-b-no-memory.png)
![Agent with memory](screenshots/part-b-memory.png)

### Part C – RAG-powered agent
Question: `"What is a program"`. The agent called `search_university_knowledge` (`{'query': 'program definition'}`), retrieved matching chunks from `L1. Introduction to Computer Science _1_.pdf` (Page 18) in the Lab 5 ChromaDB knowledge base, and answered that a program is a sequence of definitions and commands evaluated and executed by an interpreter or computer.

![RAG agent](screenshots/part-c-rag-agent.png)

### Part D – Google Calendar
![Check today's schedule](screenshots/part-d-check-schedule.png)
![Create an event, with the approval prompt](screenshots/part-d-create-event.png)
![The event in Google Calendar](screenshots/part-d-google-calendar.png)

## Observations
- **Tool selection accuracy:** Llama 3.2 3B reliably selected the right tool and arguments across all six multi-tool exercise queries (`open_calculator`, `get_current_datetime`, `open_notepad_and_write`, `find_files`, `create_text_file`, and `get_system_info`), as well as `search_student_memory`, `search_university_knowledge`, `check_schedule`, and `create_calendar_event`.
- **Relative date parsing limitations:** When asked to `"Schedule a study session tomorrow from 3 pm to 4 pm"` on Monday, 30 November 2026, the small 3B model correctly extracted `15:00` and `60` minutes duration, but passed today's date (`2026-11-30`) instead of advancing to `2026-12-01` and placed `"tomorrow"` inside the event title (`"Study session tomorrow"`). This demonstrates why human-in-the-loop approval prompts are essential before executing external write actions.
- **Memory persistence:** With `--no-memory`, the agent had no recall even within the same session. With memory enabled, personal facts were saved to `agent_memory.db` and persisted across process restarts, allowing the agent to recall `"Alex"` immediately in a fresh session.
- **RAG integration:** `mem_rag_agent.py` successfully reused the Lab 5 ChromaDB vector store (`L1. Introduction to Computer Science _1_.pdf`), grounding answers in course material rather than relying solely on pretrained weights.
- **OAuth & environment setup:** Google Calendar integration initially failed until `credentials.json` (created as a Desktop app OAuth client in Google Cloud Console with the user's Gmail added as a test user) was placed in `agent/`, after which browser consent generated `token.json` for seamless subsequent calls.

## Learning Outcomes
- Understood what an AI agent is: an LLM in a loop that decides when to call tools, receives the tool results, and then answers.
- Learned how to define tools with clear descriptions and parameters and register them with a local LLM through Ollama and LangChain.
- Learned to control desktop applications (Calculator, Notepad) from an agent and to build file and system tools.
- Understood short-term, long-term (SQLite) and working memory, and how memory changes an agent's behaviour.
- Combined the agent with the Lab 5 RAG pipeline, so it can look up university information as one of its tools.
- Learned how OAuth works for a Google API (credentials, consent, tokens) and why an agent should ask for approval before actions with side effects.
- Understood the limits of a small local model for tool use, and why tools need safeguards (input checks, no overwriting, approval, loop limits).
