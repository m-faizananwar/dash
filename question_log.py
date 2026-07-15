"""
question_log.py
Dash — Interview Question Log

Appends the REAL interview questions (after Dash's noise/confidence filtering) to
a CSV so you can review what you were asked. Only clean, classified questions are
logged — filler, background speech, and the candidate's own answers are dropped
upstream by the classifier, so nothing garbage reaches here.

CSV columns: timestamp, source, type, confidence, question
    source     — "audio" (spoken by interviewer) | "text" (Cmd+Shift+G selection)
    type       — technical_question | personal_behavioral | selected-text
    confidence — classifier confidence % (blank for hotkey selections)

Path is configurable via QUESTION_LOG_FILE (default ./data/interview_questions.csv).
Disable with QUESTION_LOG=0.
"""

from __future__ import annotations

import csv
import os
import threading
from datetime import datetime
from pathlib import Path

QUESTION_LOG_ENABLED = os.getenv("QUESTION_LOG", "1").strip().lower() not in ("0", "false", "no", "off")
QUESTION_LOG_FILE = Path(os.getenv("QUESTION_LOG_FILE", "./data/interview_questions.csv"))

_HEADER = ["timestamp", "source", "type", "confidence", "question"]
_lock = threading.Lock()
_last_logged = ""   # skip an immediate exact repeat


def log_question(question: str, qtype: str = "", source: str = "audio",
                 confidence: float | None = None) -> None:
    """Append one clean question to the CSV. No-op on blanks / immediate repeats."""
    if not QUESTION_LOG_ENABLED:
        return
    q = " ".join((question or "").split()).strip()
    if not q:
        return
    global _last_logged
    with _lock:
        if q == _last_logged:
            return
        _last_logged = q
        try:
            QUESTION_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            is_new = not QUESTION_LOG_FILE.exists()
            with open(QUESTION_LOG_FILE, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if is_new:
                    w.writerow(_HEADER)
                ts = datetime.now().astimezone().isoformat(timespec="seconds")
                conf = f"{confidence:.0f}" if isinstance(confidence, (int, float)) else ""
                w.writerow([ts, source, qtype, conf, q])
            print(f"[QLOG] Logged question → {QUESTION_LOG_FILE.name}")
        except Exception as e:
            print(f"[QLOG] Failed to log question: {e}")
