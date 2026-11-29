"""
agent_core.py - the shared engine of the tool-using agents (Lab 6).

An "agent" here is a loop:
    1. send the conversation to the LLM (Llama 3.2 3B via Ollama) together with the list of tools,
    2. if the LLM answers with a tool call, run that tool and add the result to the conversation,
    3. repeat until the LLM gives a normal text answer.
"""
import json
import os
import urllib.error
import urllib.request
from datetime import datetime

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langchain_ollama import ChatOllama

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MAX_STEPS = 5          # a turn can use at most this many LLM calls (stops endless tool loops)
PRINT_LIMIT = 600      # how many characters of a tool result are printed to the screen


def get_chat_model(**kwargs):
    """The LLM. temperature 0 makes tool choices as repeatable as possible."""
    return ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0, **kwargs)


def check_ollama():
    """Return (ok, message): is Ollama running and is the model pulled?"""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as resp:
            models = [m["name"] for m in json.load(resp).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return False, f"Cannot reach Ollama at {OLLAMA_URL}. Start the Ollama app and try again."
    if LLM_MODEL not in models and not (":" not in LLM_MODEL and LLM_MODEL + ":latest" in models):
        return False, f"Model {LLM_MODEL} is not pulled. Run: ollama pull {LLM_MODEL}"
    return True, f"Ollama is running with {LLM_MODEL}."


def today_line():
    """Tell the model today's date; a small LLM cannot know it by itself."""
    return datetime.now().strftime("Today is %A, %d %B %Y. The current local time is %I:%M %p.")


def banner(title, lines=()):
    print("\n" + "=" * 40)
    print(f" {title}")
    for line in lines:
        if line:
            print(f" {line}")
    print("=" * 40)


def run_agent_turn(llm, messages, tools, on_tool=None, max_steps=MAX_STEPS, verbose=True):
    """Run the agent loop for one user request.

    llm      - a chat model that already has the tools attached (llm.bind_tools(tools))
    messages - the conversation so far (the last message is the user's request); it is extended in place
    tools    - the list of tools; used to find and run the tool the LLM asks for
    on_tool  - optional callback(name, args, result) called after every tool run
    Returns the final text answer.
    """
    by_name = {t.name: t for t in tools}
    last_call, last_result = None, ""
    for _ in range(max_steps):
        reply = llm.invoke(messages)
        messages.append(reply)
        calls = getattr(reply, "tool_calls", None) or []
        if not calls:
            return (reply.content or "").strip() or last_result or "(no answer)"

        for call in calls:
            name, args = call["name"], call.get("args", {})
            if verbose:
                print(f"\n[TOOL SELECTED] {name}")
                print(f"[TOOL ARGUMENTS] {args}")
            if name not in by_name:
                result = f"Error: there is no tool called '{name}'. Available tools: {', '.join(by_name)}"
            elif (name, json.dumps(args, sort_keys=True, default=str)) == last_call:
                # the model asked for exactly the same call again: stop the loop
                return last_result or "I could not finish this request."
            else:
                try:
                    result = str(by_name[name].invoke(args))
                except Exception as exc:  # a tool failure must not crash the agent
                    result = f"Error while running the tool: {exc}"
            last_call = (name, json.dumps(args, sort_keys=True, default=str))
            last_result = result
            if verbose:
                shown = result if len(result) <= PRINT_LIMIT else result[:PRINT_LIMIT] + " ..."
                print(f"[TOOL RESULT] {shown}")
            if on_tool:
                on_tool(name, args, result)
            messages.append(ToolMessage(content=result, tool_call_id=call.get("id") or name, name=name))
    return last_result or "I stopped because the request needed too many steps."
