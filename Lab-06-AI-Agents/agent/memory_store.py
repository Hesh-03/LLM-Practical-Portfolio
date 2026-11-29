"""
memory_store.py - the three kinds of memory used in Part B.

SHORT-TERM memory   the recent conversation (kept in a Python list, lost when the program ends)
LONG-TERM memory    facts about the user stored in an SQLite database (survive between runs)
WORKING memory      the state of the current task, e.g. the result of the last tool call
"""
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

DEFAULT_DB = Path(__file__).resolve().parent / "agent_memory.db"

STOPWORDS = {"the", "a", "an", "is", "are", "was", "what", "who", "my", "me", "i", "you", "your", "do", "does",
             "of", "to", "in", "on", "for", "and", "about", "tell", "know", "remember", "about", "it", "that"}
FIRST_PERSON = re.compile(r"\b(i|i'm|im|i've|my|me|mine|we|our)\b", re.IGNORECASE)

EXTRACT_PROMPT = (
    "You extract facts that a user states ABOUT THEMSELVES (name, course of study, interests, preferences, "
    "location, plans). Reply with JSON only, in this form: "
    '{"memories": [{"category": "name", "fact": "The user\'s name is Alex"}]}. '
    'If the message states no personal fact, reply {"memories": []}. Never invent facts and never add '
    "anything the user did not say."
)


class MemoryManager:
    def __init__(self, db_path=None, enabled=True, max_turns=10):
        self.enabled = enabled
        self.db_path = str(db_path or DEFAULT_DB)
        self.max_turns = max_turns
        self.history = []        # short-term memory
        self.working = {}        # working memory
        if enabled:
            with closing(self._connect()) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS memories ("
                           "id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT, "
                           "fact TEXT UNIQUE COLLATE NOCASE, created_at TEXT)")

    def _connect(self):
        return sqlite3.connect(self.db_path)

    # ------------------------------------------------------------------ long-term memory (SQLite)
    def save_fact(self, category, fact):
        """Store one fact. Returns True if it was new."""
        if not self.enabled:
            return False
        with closing(self._connect()) as db, db:
            cursor = db.execute("INSERT OR IGNORE INTO memories (category, fact, created_at) VALUES (?, ?, ?)",
                                (category.strip().lower(), fact.strip(), datetime.now().isoformat(timespec="seconds")))
            return cursor.rowcount > 0

    def all_facts(self):
        if not self.enabled:
            return []
        with closing(self._connect()) as db:
            return db.execute("SELECT category, fact FROM memories ORDER BY id").fetchall()

    def search(self, query, limit=5):
        """Find stored facts whose category or text matches the words of the query."""
        if not self.enabled:
            return []
        words = [w for w in re.findall(r"[a-z0-9']+", query.lower()) if w not in STOPWORDS and len(w) > 1]
        if not words:
            return self.all_facts()[-limit:]
        stems = [w[:4] if len(w) > 4 else w for w in words]          # 'studying' also matches 'studies'
        clause = " OR ".join("category LIKE ? OR fact LIKE ?" for _ in stems)
        params = [p for s in stems for p in (f"%{s}%", f"%{s}%")]
        with closing(self._connect()) as db:
            return db.execute(f"SELECT category, fact FROM memories WHERE {clause} ORDER BY id DESC LIMIT ?",
                              params + [limit]).fetchall()

    def clear(self):
        if not self.enabled:
            return 0
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM memories").rowcount

    # ------------------------------------------------------------------ finding facts in a message
    @staticmethod
    def _rule_based(message):
        text = message.strip()
        facts = []
        tail = r"([^.,!?;]+?)(?=\s+(?:and|but)\s+i\b|\s*[.,!?;]|\s*$)"      # stop at "and I ...", punctuation or the end
        patterns = [
            (r"\bmy name is ([A-Za-z][A-Za-z'-]*)", "name", "The user's name is {0}"),
            (r"\bi(?:'m| am) (?:called|named) ([A-Za-z][A-Za-z'-]*)", "name", "The user's name is {0}"),
            (r"\bi(?:'m| am) studying " + tail, "studies", "The user is studying {0}"),
            (r"\bi study " + tail, "studies", "The user studies {0}"),
            (r"\bi live in " + tail, "location", "The user lives in {0}"),
            (r"\bmy favou?rite ([a-z ]+?) is " + tail, "favourite", "The user's favourite {0} is {1}"),
            (r"\bi (?:like|love|enjoy) " + tail, "interest", "The user likes {0}"),
        ]
        for regex, category, template in patterns:
            for match in re.finditer(regex, text, re.IGNORECASE):
                groups = [g.strip() for g in match.groups()]
                if category == "name":
                    groups[0] = groups[0].capitalize()
                facts.append((category, template.format(*groups)))
        return facts

    @staticmethod
    def _grounded(fact, message):
        """Reject a fact that shares no meaningful word with what the user actually said."""
        message = message.lower()
        words = [w for w in re.findall(r"[a-z0-9']+", fact.lower()) if len(w) > 3 and w not in STOPWORDS | {"user", "user's"}]
        return any(w[:5] in message for w in words)

    def _llm_extract(self, message, llm):
        try:
            reply = llm.invoke([SystemMessage(content=EXTRACT_PROMPT), HumanMessage(content=message)])
            data = json.loads(reply.content)
            found = []
            for item in data.get("memories", []):
                category, fact = str(item.get("category", "general")), str(item.get("fact", "")).strip()
                if fact and self._grounded(fact, message):
                    found.append((category, fact))
            return found
        except Exception:
            return []

    def extract_facts(self, message, llm=None):
        """Find new personal facts in a user message (questions never state new facts)."""
        if "?" in message:
            return []
        facts = self._rule_based(message)
        if not facts and llm is not None and FIRST_PERSON.search(message):
            facts = self._llm_extract(message, llm)
        unique, seen = [], set()
        for category, fact in facts:
            if fact.lower() not in seen:
                seen.add(fact.lower())
                unique.append((category, fact))
        return unique

    def remember(self, message, llm=None, verbose=True):
        """Detect and save new facts from the user's message. Returns the list of saved facts."""
        if not self.enabled:
            return []
        saved = [fact for category, fact in self.extract_facts(message, llm) if self.save_fact(category, fact)]
        if verbose:
            if saved:
                print("\n[NEW MEMORIES DETECTED]")
                for fact in saved:
                    print(f"[SAVED] {fact}")
            else:
                print("\n[MEMORY] No new information to save.")
        return saved

    # ------------------------------------------------------------------ short-term memory
    def add_turn(self, user_text, agent_text):
        if self.enabled:
            self.history += [HumanMessage(content=user_text), AIMessage(content=agent_text)]
            self.history = self.history[-2 * self.max_turns:]

    def recent_messages(self):
        return list(self.history) if self.enabled else []

    # ------------------------------------------------------------------ working memory
    def note_tool(self, name, args, result):
        if self.enabled:
            self.working["last_tool"] = name
            self.working["last_result"] = str(result)[:200]

    def working_text(self):
        if not self.working:
            return "empty"
        return f"last tool used: {self.working.get('last_tool')}; its result: {self.working.get('last_result')}"


def make_memory_tool(manager):
    """Create the search_student_memory tool that reads the SQLite memory."""
    @tool
    def search_student_memory(query: str) -> str:
        """Search the long-term memory for facts the user told you earlier, such as their name, course, interests or plans. Use it when the user asks about themselves or about something they said before."""
        rows = manager.search(query)
        if not rows:
            return "No matching memories found."
        return "\n".join(f"- {fact}" for _, fact in rows)
    return search_student_memory
