"""
tools_calendar.py - Part D: Google Calendar tools.

Two tools:  check_schedule (read events)  and  create_calendar_event (add an event).
The user is asked to approve before an event is created.

Setup (once): see the README. You need credentials.json (OAuth client of type "Desktop app")
in this folder. The first run opens a browser for you to sign in and creates token.json.
NEVER commit credentials.json or token.json to GitHub.
"""
import os
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path

from langchain_core.tools import tool

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"
TIMEZONE = os.getenv("CALENDAR_TIMEZONE", "Asia/Colombo")


def get_service():
    """Log in to Google (opens a browser the first time) and return the Calendar API client."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES) if TOKEN_FILE.exists() else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(f"credentials.json not found in {BASE_DIR}. Follow the Google setup steps in the README.")
            creds = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES).run_local_server(port=0)
        TOKEN_FILE.write_text(creds.to_json())
    return build("calendar", "v3", credentials=creds)


# ----------------------------------------------------------------------------- parsing helpers
def parse_date(text):
    text = (text or "today").strip().lower()
    if text in {"today", ""}:
        return date.today()
    if text == "tomorrow":
        return date.today() + timedelta(days=1)
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(f"I could not understand the date '{text}'. Use today, tomorrow or YYYY-MM-DD.")


def parse_time(text):
    cleaned = text.strip().lower().replace(".", "")
    for fmt in ("%H:%M", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p"):
        try:
            return datetime.strptime(cleaned, fmt).time()
        except ValueError:
            continue
    raise ValueError(f"I could not understand the time '{text}'. Use 24-hour HH:MM, for example 15:30.")


def _local(d, t):
    return datetime.combine(d, t).astimezone()      # attach the computer's local timezone


def _terminal_confirm(question):
    return input(f"\n[APPROVAL NEEDED] {question} (yes/no): ").strip().lower() in {"y", "yes"}


def make_calendar_tools(get_service_fn=get_service, confirm=_terminal_confirm):
    @tool
    def check_schedule(day: str = "today") -> str:
        """List the events in the user's Google Calendar for a day. day can be 'today', 'tomorrow' or a date written YYYY-MM-DD. Use it when the user asks about their schedule, plans or free time."""
        try:
            d = parse_date(day)
            service = get_service_fn()
            events = service.events().list(
                calendarId="primary", timeMin=_local(d, time.min).isoformat(), timeMax=_local(d, time.max).isoformat(),
                singleEvents=True, orderBy="startTime").execute().get("items", [])
        except Exception as exc:
            return f"Could not read the calendar: {exc}"
        if not events:
            return f"No events on {d:%A, %d %B %Y}. The whole day is free."
        lines = []
        for e in events:
            start = e["start"].get("dateTime")
            end = e["end"].get("dateTime")
            if start and end:
                when = f"{datetime.fromisoformat(start):%I:%M %p} - {datetime.fromisoformat(end):%I:%M %p}"
            else:
                when = "all day"
            lines.append(f"- {when}: {e.get('summary', '(no title)')}")
        return f"Events on {d:%A, %d %B %Y}:\n" + "\n".join(lines)

    @tool
    def create_calendar_event(title: str, date: str, start_time: str, duration_minutes: int = 60, description: str = "") -> str:
        """Create a new event in the user's Google Calendar. date is YYYY-MM-DD (use the date given at the top of the conversation to work out 'today' or 'tomorrow'); start_time is 24-hour HH:MM, for example 15:30; duration_minutes defaults to 60."""
        try:
            d = parse_date(date)
            start = _local(d, parse_time(start_time))
            end = start + timedelta(minutes=int(duration_minutes))
        except (ValueError, TypeError) as exc:
            return f"Event not created: {exc}"
        if start < datetime.now().astimezone():
            return f"Event not created: {start:%A, %d %B %Y at %I:%M %p} is in the past. Ask the user for a future time."
        question = f"Create the event '{title}' on {start:%A, %d %B %Y} from {start:%I:%M %p} to {end:%I:%M %p}?"
        if not confirm(question):
            return "The user did not approve, so the event was not created."
        body = {"summary": title, "description": description,
                "start": {"dateTime": start.isoformat(), "timeZone": TIMEZONE},
                "end": {"dateTime": end.isoformat(), "timeZone": TIMEZONE}}
        try:
            event = get_service_fn().events().insert(calendarId="primary", body=body).execute()
        except Exception as exc:
            return f"Event not created: {exc}"
        return f"Event created: '{title}' on {start:%A, %d %B %Y} from {start:%I:%M %p} to {end:%I:%M %p}. Link: {event.get('htmlLink', '')}"

    return [check_schedule, create_calendar_event]
