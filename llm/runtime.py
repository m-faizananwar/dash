"""
llm/runtime.py
Dash — Runtime-switchable LLM provider

Holds the active provider ("groq" or "gemini") for the whole session so it can
be flipped live with a hotkey (Cmd+Shift+1 → Groq, Cmd+Shift+2 → Gemini) without
restarting. Both the spoken-answer path (llm/hint_gen.py) and the hotkey path
(llm/query_gen.py) read this, and both share the same conversation memory
(text + images) — so switching providers keeps ALL prior context.
"""

from __future__ import annotations

import os
import threading

_VALID = ("groq", "gemini")
_lock = threading.Lock()

_provider = os.getenv("HOTKEY_PROVIDER", "groq").strip().lower()
if _provider not in _VALID:
    _provider = "groq"


def get_provider() -> str:
    with _lock:
        return _provider


def set_provider(name: str) -> str:
    """Set the active provider; ignores invalid names. Returns the new value."""
    global _provider
    name = (name or "").strip().lower()
    if name in _VALID:
        with _lock:
            _provider = name
    return get_provider()
