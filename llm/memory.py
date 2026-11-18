"""
llm/memory.py
Dash — Rolling Conversation Memory

A tiny thread-safe store of the most recent Q&A turns, shared across every
input path (spoken questions, selected-text hotkey, screenshot hotkey). Prompt
builders read it so follow-up questions like "and how would you optimize that?"
have the earlier context.

Only the last MEMORY_MAX_TURNS pairs are kept to bound prompt size and latency.

Memory also persists to disk (JSON) so a mid-interview restart resumes the same
context — as long as the previous activity was within MEMORY_SESSION_TTL_MINUTES.

Usage:
    from llm import memory
    memory.add_turn("What is a hash collision?", "It's when two keys ...", source="audio")
    turns = memory.get_turns()                 # list[Turn], oldest → newest
    block = memory.as_context_block()          # formatted text for a prompt
    msgs  = memory.as_gemini_contents()        # role-tagged history for Gemini
    memory.clear()                             # wipe RAM + delete the disk file
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, List

# How many prior (question, answer) pairs to remember.
MEMORY_MAX_TURNS = int(os.getenv("MEMORY_MAX_TURNS", "5"))

# ── Persistence config ──────────────────────────────────────────────────────
# Turn persistence off entirely with MEMORY_PERSIST=0.
MEMORY_PERSIST = os.getenv("MEMORY_PERSIST", "1").strip() not in ("0", "false", "False", "")
# Where the rolling memory is mirrored to disk (db/ is gitignored — good home).
MEMORY_FILE = Path(os.getenv("MEMORY_FILE", "./db/session_memory.json"))
# Resume only if the last activity was more recent than this many minutes.
MEMORY_SESSION_TTL_MINUTES = float(os.getenv("MEMORY_SESSION_TTL_MINUTES", "120"))


@dataclass
class Turn:
    question: str
    answer: str
    source: str = "audio"   # 'audio' | 'text' | 'image'
    ts: float = field(default_factory=time.time)


_turns: Deque[Turn] = deque(maxlen=MEMORY_MAX_TURNS)
_lock = threading.Lock()

# Recent screenshot queries (image + answer), kept in RAM only (never persisted —
# base64 images are large). Sequential screenshots include these as visual
# context so the model doesn't forget earlier screens.
IMAGE_CONTEXT_MAX = int(os.getenv("IMAGE_CONTEXT_MAX", "0"))  # each old screenshot costs ~1-3K tokens
_image_turns: Deque[dict] = deque(maxlen=IMAGE_CONTEXT_MAX)


def add_image_turn(answer: str, image_b64: str, image_mime: str,
                   question: str = "") -> None:
    """Remember a screenshot query (its image + the answer) for later context."""
    if not (answer or "").strip() or not image_b64:
        return
    with _lock:
        _image_turns.append({
            "question": (question or "").strip(),
            "answer": answer.strip(),
            "b64": image_b64,
            "mime": image_mime or "image/png",
        })


def get_image_turns() -> List[dict]:
    """Recent screenshot turns (image + answer), oldest → newest."""
    with _lock:
        return list(_image_turns)


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def _persist_locked() -> None:
    """Atomically mirror the current turns to disk. Caller must hold _lock."""
    if not MEMORY_PERSIST:
        return
    import json
    try:
        MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {"question": t.question, "answer": t.answer, "source": t.source, "ts": t.ts}
            for t in _turns
        ]
        # Write to a temp file in the same dir, then os.replace for atomicity.
        fd, tmp = tempfile.mkstemp(
            prefix=".session_memory_", suffix=".json.tmp", dir=str(MEMORY_FILE.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, MEMORY_FILE)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    except Exception as e:
        print(f"[MEMORY] Persist failed: {e}")


def _delete_file() -> None:
    """Remove the persistence file if present."""
    try:
        if MEMORY_FILE.exists():
            MEMORY_FILE.unlink()
    except OSError as e:
        print(f"[MEMORY] Could not remove {MEMORY_FILE}: {e}")


def _load_on_start() -> None:
    """
    On import: if persistence is on and a recent session file exists, resume the
    last MEMORY_MAX_TURNS turns into the deque. Stale files are discarded.
    """
    if not MEMORY_PERSIST:
        return
    import json
    if not MEMORY_FILE.exists():
        return
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[MEMORY] Could not read {MEMORY_FILE}: {e}")
        return

    if not isinstance(data, list) or not data:
        _delete_file()
        return

    # Freshness gate: base it on the most recent turn's timestamp.
    latest_ts = 0.0
    for item in data:
        try:
            latest_ts = max(latest_ts, float(item.get("ts", 0.0)))
        except (TypeError, ValueError):
            pass
    age_minutes = (time.time() - latest_ts) / 60.0 if latest_ts else float("inf")
    if age_minutes > MEMORY_SESSION_TTL_MINUTES:
        print(
            f"[MEMORY] Previous session is stale "
            f"({age_minutes:.0f} min > {MEMORY_SESSION_TTL_MINUTES:.0f} min TTL) — starting fresh."
        )
        _delete_file()
        return

    # Load the last MEMORY_MAX_TURNS turns (deque maxlen enforces the cap anyway).
    restored = 0
    for item in data[-MEMORY_MAX_TURNS:]:
        try:
            q = (item.get("question") or "").strip()
            a = (item.get("answer") or "").strip()
            if not a:
                continue
            _turns.append(Turn(
                question=q,
                answer=a,
                source=item.get("source", "audio"),
                ts=float(item.get("ts", time.time())),
            ))
            restored += 1
        except Exception:
            continue

    if restored:
        print(f"[MEMORY] Resumed {restored} turn(s) from previous session.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def add_turn(question: str, answer: str, source: str = "audio") -> None:
    """Record a completed Q&A pair. Blank/failed answers are skipped."""
    q = (question or "").strip()
    a = (answer or "").strip()
    if not a:
        return
    with _lock:
        _turns.append(Turn(question=q, answer=a, source=source))
        _persist_locked()


def get_turns() -> List[Turn]:
    """Return a snapshot of remembered turns, oldest → newest."""
    with _lock:
        return list(_turns)


def clear() -> None:
    """Wipe RAM memory (text + images) and delete the on-disk session file."""
    with _lock:
        _turns.clear()
        _image_turns.clear()
        _delete_file()
    print("[MEMORY] Cleared")


def as_context_block() -> str:
    """
    Render prior turns as a plain-text block for text-only model prompts.
    Returns "" when there is no history yet.
    """
    turns = get_turns()
    if not turns:
        return ""
    lines: List[str] = []
    for t in turns:
        q = t.question if t.question else "(screen selection)"
        lines.append(f"Q: {q}\nA: {t.answer}")
    return "\n\n".join(lines)


def as_gemini_contents() -> List[dict]:
    """
    Render prior turns as Gemini `contents` entries (role-tagged user/model),
    oldest → newest, for genuine multi-turn context.
    """
    contents: List[dict] = []
    for t in get_turns():
        user_text = t.question if t.question else "(the earlier screen selection)"
        contents.append({"role": "user", "parts": [{"text": user_text}]})
        contents.append({"role": "model", "parts": [{"text": t.answer}]})
    return contents


# On import, attempt to resume a recent previous session.
_load_on_start()
