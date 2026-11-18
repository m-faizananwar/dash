"""Full session log: every question and its answer, appended to a Markdown file.

The overlay only shows one answer card at a time, so this file is the place to
read a whole practice session afterwards, in order. Gitignored by default.
"""
import os
import threading
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
ENABLED = os.getenv("SESSION_LOG", "1").strip().lower() in ("1", "true", "yes", "on")
LOG_FILE = Path(os.getenv("SESSION_LOG_FILE", str(_ROOT / "data" / "session_log.md")))
_lock = threading.Lock()


def log_turn(question: str, answer: str, source: str = "audio") -> None:
    if not ENABLED or not (answer or "").strip():
        return
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = (f"\n## {stamp} · {source}\n\n"
                 f"**Q:** {(question or '').strip()}\n\n"
                 f"{answer.strip()}\n")
        with _lock, LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(entry)
    except Exception as e:  # never let logging break the pipeline
        print(f"[SESSION LOG] Could not write: {e}")
