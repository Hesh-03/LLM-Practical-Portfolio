"""
calculator_agent.py - Part A (calculator agent) and the multi-tool exercise.

    python calculator_agent.py                    # all tools (exercise)
    python calculator_agent.py --tools calculator # Part A: calculator only

The agent has no memory: every request is handled on its own.
"""
import argparse
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from agent_core import banner, check_ollama, get_chat_model, run_agent_turn, today_line
from tools_basic import ALL_TOOLS, CALCULATOR_TOOLS

SYSTEM_PROMPT = (
    "You are a helpful desktop assistant on a Windows computer. You can use tools. "
    "Rules: for any calculation call open_calculator; for the date or time call get_current_datetime; "
    "to open Notepad and write text call open_notepad_and_write; to look for files call find_files; "
    "to create a file call create_text_file; for computer specifications call get_system_info. "
    "Never calculate or guess in your head and never invent a tool result. "
    "After a tool result arrives, tell the user the answer in one or two short sentences. "
    "If no tool is needed (for example a greeting), just answer normally. "
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tools", choices=["calculator", "all"], default="all")
    args = parser.parse_args()
    tools = CALCULATOR_TOOLS if args.tools == "calculator" else ALL_TOOLS

    ok, message = check_ollama()
    print(message)
    if not ok:
        sys.exit(1)
    banner("TOOL-USING AI AGENT", [f"Tools: {', '.join(t.name for t in tools)}", "Type 'exit' to quit"])
    llm = get_chat_model().bind_tools(tools)

    while True:
        user_text = input("\nYou: ").strip()
        if user_text.lower() in {"exit", "quit", "q"}:
            break
        if not user_text:
            continue
        messages = [SystemMessage(content=SYSTEM_PROMPT + today_line()), HumanMessage(content=user_text)]
        answer = run_agent_turn(llm, messages, tools)
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
