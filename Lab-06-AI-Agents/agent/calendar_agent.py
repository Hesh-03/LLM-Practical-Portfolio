"""
calendar_agent.py - Part D: the agent with Google Calendar tools.

Tools: calculator, search_student_memory, search_university_knowledge, check_schedule, create_calendar_event.
Needs credentials.json in this folder (see the README for the Google setup). The agent asks for your
approval before it creates an event.

    python calendar_agent.py
"""
from mem_agent import run

if __name__ == "__main__":
    run("STUDENT AI AGENT WITH GOOGLE CALENDAR", include_rag=True, include_calendar=True)
