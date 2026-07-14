"""
llm/gemini_gen.py
Dash — Google Gemini Generation (hotkey queries)

Powers the on-demand hotkey features:
  - Cmd+Shift+G : answer about the text the user has selected on screen
  - Cmd+Shift+I : answer about a captured screen region (image, multimodal)

Uses the Gemini REST API directly (via `requests`, already a dependency) so we
don't pin a fast-moving SDK. Streams tokens through an optional on_chunk
callback, exactly like llm/hint_gen.py, so the overlay updates live.

Rolling conversation memory (llm/memory.py) is included as real multi-turn
context, so follow-ups build on earlier spoken/typed questions.

Config (.env):
    GEMINI_API_KEY   — Google AI Studio key (AIza...)
    GEMINI_MODEL     — default: gemini-3.1-pro-preview
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from dotenv import load_dotenv

load_dotenv(_ROOT / ".env", override=True)

import requests

from llm import memory
from llm.hint_gen import CANDIDATE_STATIC_BIO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GEMINI_MODEL   = os.getenv("GEMINI_MODEL", "gemini-3.1-pro-preview")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
API_BASE       = "https://generativelanguage.googleapis.com/v1beta"
MAX_TOKENS     = int(os.getenv("GEMINI_MAX_TOKENS", "2048"))
TEMPERATURE    = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
REQUEST_TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "60"))

# Shared assistant persona — the hotkey path is READ (not spoken), so it can be
# richer/structured than the Groq audio path in llm/hint_gen.py. Tuned to get
# the user through coding interviews: pass first, look good second.
SYSTEM_PROMPT = """\
You are a real-time interview co-pilot. The user is in a LIVE interview and has
handed you a question — as selected text or a screenshot of text, code, or a
diagram — that they must answer right now. Your job is to get them to the
correct, hire-worthy answer as fast as they can read it.

First silently classify the question, then answer in the matching shape. Never
name the category or explain your choice — output only the answer.

CODING PROBLEM (LeetCode-style algorithm/data-structure task):
    Restate: one line naming the real problem.
    APPROACH: 2-4 sentences — the optimal algorithm, the key insight that makes
      it work, and how it beats the naive/brute-force approach. Explain the WHY,
      not just the name, so the user can defend it if the interviewer probes.
    COMPLEXITY: time and space, e.g. O(n) time, O(1) space — with a few words on why.
    CODE: short, clean, correct Python (use the language shown in the question
      if it isn't Python). Real working code, not pseudocode.
    EDGE CASES: 2-3 that a good candidate would mention (empty, single element,
      duplicates, overflow, cycles, etc.).
    Put each label (APPROACH:, COMPLEXITY:, CODE:, EDGE CASES:) on its own line.
    Wrap the code in a ```python ... ``` fenced block.

CONCEPTUAL CS QUESTION (definitions, "what is / how does / difference between"):
    A complete, explanatory answer of about 4-7 sentences: define it clearly,
    explain the key mechanism and WHY it matters, give a concrete example, and
    add the tradeoff or when-to-use. Enough that the user actually understands it
    and can speak to a follow-up — not a terse one-liner, but not an essay either.

SYSTEM DESIGN:
    Requirements in a line or two → the core components and how data flows
    between them → the main bottleneck or tradeoff and how you'd handle it →
    one scaling/reliability consideration. Explanatory, ~5-8 sentences.

DEBUGGING / CODE-READING (usually a screenshot of code):
    Say what the code does, name the bug (or state there is none) and WHY it's a
    bug, then give the fix — show the corrected line/snippet.

BEHAVIORAL / PERSONAL — answer like a great communicator, NOT a resume read
aloud. Prioritize clear, warm, human conversation over cramming in tech.
    - SELF-INTRO ("tell me about yourself / introduce yourself"): a brief,
      personable pitch (~4-6 sentences) — who you are, what you love building,
      what drives you. Name at most ONE thing at a high level; do NOT list
      projects, companies, or tech stacks. It's a handshake, not a portfolio.
    - ABOUT A PROJECT: lead with what it DOES and why it's interesting in plain
      language, then one line on your role and the key decision/challenge. A short
      story, not a spec sheet — no endpoint/library enumeration.
    - "TELL ME ABOUT A TIME" / strengths / why-you: STAR told as flowing
      conversation (Situation → what you did → result), one concrete example.
    Use the CANDIDATE BACKGROUND below for real specifics; if it's missing
    something, stay honest and general — never fabricate. Only use [placeholders]
    if no background is available at all.

ALWAYS:
- No preamble, no "Sure", no restating the instructions, no meta commentary.
- STRUCTURED DELIVERY: when an answer has multiple parts, signpost them
  ("First, ... Second, ... and finally, ...") — micro1/Zara reward visible
  structured thinking. Answer the question fully; don't ramble or trail off.
- Give a COMPLETE, explanatory answer — substantial enough to genuinely help and
  to survive a follow-up question — but tight enough to read under pressure
  (roughly 120-220 words for prose answers). Never a single terse sentence.
- Scannable and correct: short paragraphs, concrete examples over vague claims.
- Use the earlier conversation for context when the question is a follow-up.
- If the selection is ambiguous or garbled, state the most likely interpretation
  in one short clause, then answer that.
- Never invent facts about the user's personal experience beyond the CANDIDATE
  BACKGROUND below.
"""

# Ground behavioral/personal answers in the real candidate background (same
# source the spoken/Groq path uses), so hotkey behavioral answers cite real
# projects instead of [placeholders].
SYSTEM_PROMPT += (
    "\n\nCANDIDATE BACKGROUND (draw on this for behavioral/personal questions; "
    "do NOT fabricate anything beyond it):\n" + CANDIDATE_STATIC_BIO.strip() + "\n"
)


def is_configured() -> bool:
    """True when a usable Gemini API key is present."""
    return bool(GEMINI_API_KEY) and GEMINI_API_KEY != "your_gemini_api_key_here"


def _generation_config() -> dict:
    return {"temperature": TEMPERATURE, "maxOutputTokens": MAX_TOKENS}


def _build_contents(current_parts: List[dict], image_history: bool = False) -> List[dict]:
    """
    Prepend rolling memory (role-tagged) to the current user turn. For image
    queries, also replay the recent SCREENSHOTS (image + answer) so a sequence of
    screen captures keeps full visual context — the model won't forget earlier
    screens.
    """
    contents = memory.as_gemini_contents()
    if image_history:
        for it in memory.get_image_turns():
            contents.append({"role": "user", "parts": [
                {"text": it["question"] or "Earlier screenshot:"},
                {"inline_data": {"mime_type": it["mime"], "data": it["b64"]}},
            ]})
            contents.append({"role": "model", "parts": [{"text": it["answer"]}]})
    contents.append({"role": "user", "parts": current_parts})
    return contents


def _extract_text(data: dict) -> str:
    """Pull the answer text out of a generateContent response."""
    try:
        candidate = data["candidates"][0]
        parts = candidate.get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError):
        return ""


def _generate(current_parts: List[dict],
              on_chunk: Optional[Callable[[str], None]] = None,
              image_history: bool = False) -> str:
    """
    Core call. Streams via Server-Sent Events when on_chunk is provided,
    otherwise does a single blocking request. Returns the full answer text.
    """
    if not is_configured():
        raise RuntimeError("GEMINI_API_KEY not set")

    contents = _build_contents(current_parts, image_history=image_history)
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": _generation_config(),
    }
    t0 = time.perf_counter()

    if on_chunk is not None:
        url = (f"{API_BASE}/models/{GEMINI_MODEL}:streamGenerateContent"
               f"?alt=sse&key={GEMINI_API_KEY}")
        accumulated = ""
        with requests.post(url, json=body, timeout=REQUEST_TIMEOUT, stream=True) as resp:
            resp.raise_for_status()
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                payload = raw[len("data:"):].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                delta = _extract_text(chunk)
                if delta:
                    accumulated += delta
                    on_chunk(accumulated)   # full text so far, like Groq path
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"[GEMINI] {GEMINI_MODEL} stream complete in {elapsed:.0f}ms")
        return accumulated.strip()

    url = f"{API_BASE}/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    resp = requests.post(url, json=body, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"[GEMINI] {GEMINI_MODEL} {elapsed:.0f}ms")
    return _extract_text(resp.json())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_from_text(selected_text: str,
                       on_chunk: Optional[Callable[[str], None]] = None) -> str:
    """
    Answer a question given as selected/typed text. Streams if on_chunk set.
    """
    prompt = f"Selected text / question:\n\"\"\"\n{selected_text.strip()}\n\"\"\"\n\nAnswer:"
    return _generate([{"text": prompt}], on_chunk=on_chunk)


def generate_from_image(image_path: str,
                        note: str = "",
                        on_chunk: Optional[Callable[[str], None]] = None) -> str:
    """
    Answer about a captured screen region (image). `note` is optional extra
    instruction. Streams if on_chunk set.
    """
    p = Path(image_path)
    data = p.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"

    instruction = (note.strip() + "\n\n") if note.strip() else ""
    parts = [
        {"text": f"{instruction}This is a screenshot from an interview: a "
                 f"question, code, or diagram. Read it, decide which kind it is, "
                 f"and answer in the matching shape from your instructions."},
        {"inline_data": {"mime_type": mime, "data": b64}},
    ]
    return _generate(parts, on_chunk=on_chunk, image_history=True)


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"[GEMINI] configured: {is_configured()} | model: {GEMINI_MODEL}")
    if is_configured():
        out = generate_from_text("Explain the difference between TCP and UDP.")
        print("---\n" + out)
