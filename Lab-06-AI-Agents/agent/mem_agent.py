"""
mem_agent.py - Part B: an agent with memory (and the engine reused by Parts C and D).

    python mem_agent.py               # agent with memory
    python mem_agent.py --no-memory   # same agent with all memory switched off (for comparison)

Tools: calculator and search_student_memory.
Memory: short-term (recent conversation), long-term (SQLite file agent_memory.db) and working memory.
Commands while chatting:  /memory  show everything stored,  /forget  delete the long-term memory,  exit
"""
import argparse
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from agent_core import banner, check_ollama, get_chat_model, run_agent_turn, today_line
from memory_store import MemoryManager, make_memory_tool
from tools_basic import calculator

BASE_RULES = (
    "You are an intelligent student assistant. You can use tools. "
    "Rules: for any maths call calculator; "
    "when the user asks about themselves or something they told you before (their name, course, interests, plans) "
    "call search_student_memory. "
)
RAG_RULE = ("For any question about the university, degree programmes, subjects, modules, rules or policies "
            "call search_university_knowledge and answer only from what it returns; if it returns nothing useful, "
            "say you could not find it. ")
CALENDAR_RULE = ("For questions about the user's schedule or free time call check_schedule. "
                 "To add something to the calendar call create_calendar_event; never claim an event was created "
                 "unless the tool result says so. ")
END_RULES = ("Do NOT call a tool for greetings or small talk. Never invent a tool result. "
             "If a tool says no memory was found, say you do not know yet. Keep answers short. ")


def build_system_prompt(manager, include_rag, include_calendar):
    prompt = BASE_RULES + (RAG_RULE if include_rag else "") + (CALENDAR_RULE if include_calendar else "") + END_RULES
    prompt += today_line()
    if manager.enabled:
        prompt += f" Working memory: {manager.working_text()}."
    return prompt


def run(title, include_rag=False, include_calendar=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-memory", action="store_true", help="switch all memory off")
    args = parser.parse_args()

    ok, message = check_ollama()
    print(message)
    if not ok:
        sys.exit(1)

    manager = MemoryManager(enabled=not args.no_memory)
    tools = [calculator, make_memory_tool(manager)]
    if include_rag:
        from tools_rag import rag_available, search_university_knowledge
        print(rag_available()[1])
        tools.append(search_university_knowledge)
    if include_calendar:
        from tools_calendar import make_calendar_tools
        tools += make_calendar_tools()

    banner(title, ["MEMORY: OFF" if args.no_memory else "SHORT-TERM MEMORY",
                   "" if args.no_memory else "LONG-TERM SQLITE MEMORY",
                   "" if args.no_memory else "WORKING MEMORY",
                   f"Tools: {', '.join(t.name for t in tools)}"])
    llm = get_chat_model().bind_tools(tools)
    extractor = get_chat_model(format="json")      # used only to spot new facts about the user

    while True:
        user_text = input("\nYou: ").strip()
        low = user_text.lower()
        if low in {"exit", "quit", "q"}:
            break
        if not user_text:
            continue
        if low == "/memory":
            facts = manager.all_facts()
            print("Long-term memory:" if facts else "Long-term memory is empty.")
            for _, fact in facts:
                print(f"  - {fact}")
            continue
        if low == "/forget":
            print(f"Deleted {manager.clear()} stored memories.")
            continue

        manager.remember(user_text, extractor)                                  # long-term memory: save new facts
        messages = ([SystemMessage(content=build_system_prompt(manager, include_rag, include_calendar))]
                    + manager.recent_messages()                                 # short-term memory: earlier turns
                    + [HumanMessage(content=user_text)])
        answer = run_agent_turn(llm, messages, tools, on_tool=manager.note_tool)  # working memory is updated here
        manager.add_turn(user_text, answer)
        if manager.enabled:
            print("\n[SHORT-TERM MEMORY] Conversation updated.")
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    run("INTELLIGENT STUDENT AI AGENT")
