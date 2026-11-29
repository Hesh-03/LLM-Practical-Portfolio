"""
tools_basic.py - the tools for Part A (calculator) and the multi-tool exercise.

Every function decorated with @tool becomes a tool the LLM can call. The docstring is what the
LLM reads to decide when to use it, so it is written for the model.
"""
import ast
import fnmatch
import operator
import os
import platform
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

WORKSPACE = Path(__file__).resolve().parent / "agent_workspace"   # default folder for created files


# ----------------------------------------------------------------------------- safe calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _clean_expression(expression):
    text = str(expression).strip().rstrip("=").replace("×", "*").replace("÷", "/").replace("^", "**")
    text = text.replace(",", "")
    return re.sub(r"(?<=[\d)\s])[xX](?=[\d(\s])", "*", text)   # "25 x 4" -> "25 * 4"


def safe_eval(expression):
    """Evaluate a maths expression without using eval(): only numbers and + - * / // % ** are allowed."""
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e6):
                raise ValueError("that power is too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("only numbers and the operators + - * / // % ** are allowed")

    try:
        value = walk(ast.parse(_clean_expression(expression), mode="eval"))
    except ZeroDivisionError:
        raise ValueError("cannot divide by zero")
    except SyntaxError:
        raise ValueError(f"'{expression}' is not a valid maths expression")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value


def format_number(value):
    return f"{value:.10g}" if isinstance(value, float) else str(value)


@tool
def calculator(expression: str) -> str:
    """Calculate a maths expression such as '25 * 4' or '(12 + 8) / 5'. Use this for ANY arithmetic; never calculate in your head."""
    try:
        return f"{expression} = {format_number(safe_eval(expression))}"
    except ValueError as exc:
        return f"Calculation error: {exc}"


# ----------------------------------------------------------------------------- desktop helpers (Windows)
def _focus_window(title_part, timeout=8.0):
    """Bring the window whose title contains `title_part` to the front. Returns True on success."""
    import pygetwindow as gw
    deadline = time.time() + timeout
    while time.time() < deadline:
        windows = [w for w in gw.getWindowsWithTitle(title_part) if w.title]
        if windows:
            window = windows[0]
            try:
                window.activate()
            except Exception:
                try:
                    window.minimize()
                    window.restore()
                except Exception:
                    pass
            time.sleep(0.5)
            return True
        time.sleep(0.5)
    return False


@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator app and type a maths expression into it, e.g. '7*4' or '25*4'. Use this whenever the user wants something calculated."""
    try:
        value = safe_eval(expression)
    except ValueError as exc:
        return f"Calculation error: {exc}"
    typed = re.sub(r"\s+", "", _clean_expression(expression))      # a space key could press a Calculator button
    if not re.fullmatch(r"-?\d+(?:\.\d+)?(?:[+\-*/]-?\d+(?:\.\d+)?)*", typed):   # plain arithmetic only
        return (f"The Standard Calculator cannot take '{expression}' from the keyboard (powers, brackets or "
                f"remainders), so I did not type it. The result is {format_number(value)}.")
    try:
        import pyautogui
        subprocess.Popen("calc.exe")
        if not _focus_window("Calculator"):
            return f"Could not find the Calculator window. The result is {format_number(value)}."
        pyautogui.press("esc")                    # clear anything already typed
        pyautogui.write(typed, interval=0.15)     # type the expression key by key
        pyautogui.press("enter")                  # press =
        return f"Entered {typed} into Windows Calculator. The result is {format_number(value)}."
    except Exception as exc:
        return f"Could not control the Calculator app ({exc}). The result is {format_number(value)}."


# ----------------------------------------------------------------------------- exercise tools
@tool
def get_current_datetime() -> str:
    """Get today's date, the day of the week and the current local time."""
    now = datetime.now()
    return now.strftime("%A, %d %B %Y, %I:%M %p") + f" (timezone: {time.tzname[0]})"


@tool
def open_notepad_and_write(text: str) -> str:
    """Open Windows Notepad and type the given text into it."""
    try:
        import pyautogui
        subprocess.Popen("notepad.exe")
        if not _focus_window("Notepad"):
            return "Could not find the Notepad window."
        pyautogui.write(text, interval=0.03)
        return f"Opened Notepad and typed: {text}"
    except Exception as exc:
        return f"Could not control Notepad: {exc}"


def _normalise_pattern(pattern):
    """'pdf' / '.pdf' -> '*.pdf';  'report' -> '*report*';  '*.txt' stays as it is."""
    pattern = pattern.strip()
    if "*" in pattern or "?" in pattern:
        return pattern
    if pattern.startswith("."):
        return "*" + pattern
    if re.fullmatch(r"[A-Za-z0-9]{2,5}", pattern) and pattern.lower() in {
            "pdf", "txt", "docx", "doc", "xlsx", "csv", "pptx", "png", "jpg", "jpeg", "py", "ipynb", "zip", "md"}:
        return "*." + pattern
    return f"*{pattern}*"


@tool
def find_files(directory: str, pattern: str) -> str:
    """Search a folder (and its sub-folders) for files by name or extension. Examples of pattern: 'pdf', '*.txt', 'report'. directory is a full folder path such as 'D:\\MSC AI'."""
    root = Path(directory.strip().strip('"'))
    if not root.is_dir():
        return f"The folder '{directory}' does not exist."
    wanted = _normalise_pattern(pattern).lower()
    found, deadline = [], time.time() + 20          # never search for more than 20 seconds
    for folder, _, files in os.walk(root):
        for name in files:
            if fnmatch.fnmatch(name.lower(), wanted):
                found.append(str(Path(folder) / name))
        if len(found) >= 50 or time.time() > deadline:
            break
    if not found:
        return f"No files matching '{pattern}' were found in {directory}."
    shown = "\n".join(f"- {p}" for p in found[:50])
    return f"Found {len(found)} file(s) matching '{pattern}' in {directory}:\n{shown}"


_PROTECTED = [p for p in (os.environ.get("SystemRoot"), os.environ.get("ProgramFiles"),
                          os.environ.get("ProgramFiles(x86)")) if p]


@tool
def create_text_file(filename: str, content: str, directory: str = "") -> str:
    """Create a new text file with the given content. filename is e.g. 'test.txt'; directory is the folder to create it in (leave empty for the default agent_workspace folder). It will not overwrite an existing file."""
    name = filename.strip().strip('"')
    if os.sep in name or "/" in name:                      # the model sometimes passes a full path
        path = Path(name)
        name, directory = path.name, directory or str(path.parent)
    folder = Path(directory.strip().strip('"')) if directory.strip() else WORKSPACE
    if not name or name in {".", ".."}:
        return "Error: a file name is required."
    if any(str(folder).lower().startswith(p.lower()) for p in _PROTECTED):
        return "Error: I am not allowed to create files in system folders."
    target = folder / name
    if target.exists():
        return f"The file {target} already exists, so I did not overwrite it."
    try:
        folder.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"Error: could not create the file ({exc})."
    return f"Created {target} with {len(content)} characters."


def _memory_gb():
    """Total and available RAM in GB (Windows via ctypes, Linux via /proc/meminfo)."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 1024**3, status.ullAvailPhys / 1024**3
        info = dict(line.split(":", 1) for line in open("/proc/meminfo").read().splitlines() if ":" in line)
        kb = lambda key: int(info[key].split()[0]) / 1024**2
        return kb("MemTotal"), kb("MemAvailable")
    except Exception:
        return None, None


@tool
def get_system_info() -> str:
    """Get the computer's specifications: operating system, processor, number of CPU cores and memory (RAM)."""
    total, free = _memory_gb()
    lines = [
        f"Operating system: {platform.system()} {platform.release()} ({platform.version()})",
        f"Architecture: {platform.machine()}",
        f"Processor: {platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER', 'unknown')}",
        f"CPU cores (logical): {os.cpu_count()}",
        f"Memory (RAM): {total:.1f} GB total, {free:.1f} GB available" if total else "Memory (RAM): unknown",
        f"Python: {platform.python_version()}",
    ]
    return "\n".join(lines)


CALCULATOR_TOOLS = [open_calculator]
ALL_TOOLS = [open_calculator, get_current_datetime, open_notepad_and_write, find_files, create_text_file, get_system_info]
