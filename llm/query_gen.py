"""
llm/query_gen.py
Dash — Hotkey Query Dispatcher (Groq-first, Gemini fallback)

Routes the on-demand hotkey queries (Cmd+Shift+G selected text, Cmd+Shift+I
screen region) to the configured provider:

    HOTKEY_PROVIDER=groq    (default) → Groq first, Gemini fallback
    HOTKEY_PROVIDER=gemini            → Gemini first, Groq fallback

Groq is ~10x faster (sub-second vs ~6s); Gemini 3 Pro is stronger on hard
problems. Both use the same interview-tuned SYSTEM_PROMPT from gemini_gen and
the same rolling conversation memory, so answers are interchangeable.

Text queries use LLM_MODEL (llama-3.3-70b-versatile). Image queries need a
vision model — GROQ_VISION_MODEL (llama-4-scout by default).
"""

from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from llm.groq_opts import groq_extra, token_budget
from dotenv import load_dotenv

load_dotenv(_ROOT / ".env", override=True)

from llm import gemini_gen, memory, runtime
from llm.gemini_gen import SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
HOTKEY_PROVIDER   = os.getenv("HOTKEY_PROVIDER", "groq").strip().lower()
GROQ_API_KEY      = os.getenv("GROQ_API_KEY", "").strip()
GROQ_TEXT_MODEL   = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL",
                              "qwen/qwen3.8-27b")
MAX_TOKENS        = int(os.getenv("HOTKEY_MAX_TOKENS", "1024"))
TEMPERATURE       = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))


def _groq_keys() -> List[str]:
    """Primary + fallback Groq keys, in try order (skips blanks/placeholders)."""
    seen, out = set(), []
    for k in (GROQ_API_KEY, os.getenv("GROQ_API_KEY_FALLBACK", "")):
        k = (k or "").strip()
        if k and k != "your_groq_api_key_here" and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _groq_configured() -> bool:
    return len(_groq_keys()) > 0


def is_configured() -> bool:
    """True when at least one hotkey-capable provider has a key."""
    return _groq_configured() or gemini_gen.is_configured()


# ---------------------------------------------------------------------------
# Groq path (OpenAI-compatible chat, streaming)
# ---------------------------------------------------------------------------

def _memory_messages(image_history: bool = False) -> List[dict]:
    """
    Rolling memory as alternating user/assistant chat messages. When
    image_history is set, also replay recent SCREENSHOTS (image + answer) so a
    sequence of screen captures keeps full visual context.
    """
    msgs: List[dict] = []
    for t in memory.get_turns():
        q = t.question if t.question else "(the earlier screen selection)"
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": t.answer})
    if image_history:
        for it in memory.get_image_turns():
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": it["question"] or "Earlier screenshot:"},
                {"type": "image_url",
                 "image_url": {"url": f"data:{it['mime']};base64,{it['b64']}"}},
            ]})
            msgs.append({"role": "assistant", "content": it["answer"]})
    return msgs


def _call_groq(user_content, model: str,
               on_chunk: Optional[Callable[[str], None]] = None,
               image_history: bool = False) -> str:
    """
    Groq chat call with the shared system prompt + memory context. Tries the
    primary key, then the fallback key (each has its own daily budget); raises
    only if all keys fail (so the caller can fall back to Gemini).
    `user_content` is a string (text) or a content-parts list (vision).
    """
    keys = _groq_keys()
    last_err = None
    fallback = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
    models = [model] if model == GROQ_VISION_MODEL else list(dict.fromkeys([model, fallback]))
    for m in models:
        for i, key in enumerate(keys):
            try:
                return _call_groq_with_key(key, user_content, m, on_chunk, image_history)
            except Exception as e:
                last_err = e
                print(f"[QUERY] Groq {m} key #{i} failed ({str(e)[:160]}); trying next ...")
    raise last_err if last_err else RuntimeError("No Groq keys configured")


def _call_groq_with_key(api_key: str, user_content, model: str,
                        on_chunk: Optional[Callable[[str], None]] = None,
                        image_history: bool = False) -> str:
    from groq import Groq
    client = Groq(api_key=api_key, max_retries=0, timeout=20.0)
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + _memory_messages(image_history=image_history)
        + [{"role": "user", "content": user_content}]
    )
    t0 = time.perf_counter()

    if on_chunk is not None:
        stream = client.chat.completions.create(
            model=model, messages=messages,
            max_tokens=token_budget(model, MAX_TOKENS), extra_body=groq_extra(model), temperature=TEMPERATURE, stream=True,
        )
        accumulated = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                accumulated += delta
                on_chunk(accumulated)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"[QUERY] Groq ({model}) stream complete in {elapsed:.0f}ms")
        return accumulated.strip()

    response = client.chat.completions.create(
        model=model, messages=messages,
        max_tokens=token_budget(model, MAX_TOKENS), extra_body=groq_extra(model), temperature=TEMPERATURE,
    )
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"[QUERY] Groq ({model}) {elapsed:.0f}ms")
    return response.choices[0].message.content.strip()


def _groq_from_text(selected_text: str,
                    on_chunk: Optional[Callable[[str], None]] = None) -> str:
    prompt = (f"Selected text / question:\n\"\"\"\n{selected_text.strip()}\n\"\"\"\n\n"
              "Answer:")
    return _call_groq(prompt, GROQ_TEXT_MODEL, on_chunk=on_chunk)


def _groq_from_image(image_path: str, note: str = "",
                     on_chunk: Optional[Callable[[str], None]] = None) -> str:
    p = Path(image_path)
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    instruction = (note.strip() + "\n\n") if note.strip() else ""
    content = [
        {"type": "text",
         "text": f"{instruction}This is a screenshot of an interview question, "
                 f"code, or diagram. Answer it."},
        {"type": "image_url",
         "image_url": {"url": f"data:{mime};base64,{b64}"}},
    ]
    return _call_groq(content, GROQ_VISION_MODEL, on_chunk=on_chunk, image_history=True)


# ---------------------------------------------------------------------------
# Public API — provider dispatch with automatic fallback
# ---------------------------------------------------------------------------

def _dispatch(primary_name: str, primary, fallback_name: str, fallback,
              on_chunk: Optional[Callable[[str], None]] = None) -> str:
    try:
        return primary(on_chunk)
    except Exception as e:
        print(f"[QUERY] {primary_name} failed ({e}) — falling back to {fallback_name} ...")
        return fallback(on_chunk)


def generate_from_text(selected_text: str,
                       on_chunk: Optional[Callable[[str], None]] = None) -> str:
    """Answer a selected-text question via the configured provider chain."""
    groq_call   = lambda cb: _groq_from_text(selected_text, on_chunk=cb)
    gemini_call = lambda cb: gemini_gen.generate_from_text(selected_text, on_chunk=cb)

    if runtime.get_provider() == "gemini" and gemini_gen.is_configured():
        return _dispatch("Gemini", gemini_call, "Groq", groq_call, on_chunk)
    if _groq_configured():
        return _dispatch("Groq", groq_call, "Gemini", gemini_call, on_chunk)
    return gemini_call(on_chunk)


def _ocr_then_text(image_path: str, note: str = "",
                   on_chunk: Optional[Callable[[str], None]] = None) -> str:
    """Read the screenshot on-device and answer with the text model. Used when
    the vision model is rate-limited, so a screenshot never waits ~10-60s."""
    from llm import ocr
    import time as _t
    t0 = _t.perf_counter()
    text = ocr.read_text(image_path)
    if not text:
        raise RuntimeError("OCR found no text in the screenshot")
    print(f"[OCR] Read {len(text)} chars in {(_t.perf_counter() - t0) * 1000:.0f}ms → text model")
    prompt = ((note.strip() + "\n\n") if note.strip() else "") + (
        "Text read from a screenshot of an interview question, code, or diagram "
        "(OCR, may contain small errors):\n\"\"\"\n" + text[:6000] + "\n\"\"\"\n\nAnswer it.")
    return _call_groq(prompt, GROQ_TEXT_MODEL, on_chunk=on_chunk)


def generate_from_image(image_path: str, note: str = "",
                        on_chunk: Optional[Callable[[str], None]] = None) -> str:
    """Answer a screenshot question via the configured provider chain.
    SCREENSHOT_MODE=vision (default) sends the image to the vision model and
    falls back to on-device OCR + text model; SCREENSHOT_MODE=ocr always uses
    OCR first (fastest, text-only questions)."""
    vision_call = lambda cb: _groq_from_image(image_path, note, on_chunk=cb)
    ocr_call    = lambda cb: _ocr_then_text(image_path, note, on_chunk=cb)
    if os.getenv("SCREENSHOT_MODE", "vision").strip().lower() == "ocr":
        groq_call = lambda cb: _dispatch("OCR", ocr_call, "Groq vision", vision_call, cb)
    else:
        groq_call = lambda cb: _dispatch("Groq vision", vision_call, "OCR", ocr_call, cb)
    gemini_call = lambda cb: gemini_gen.generate_from_image(image_path, note, on_chunk=cb)

    if runtime.get_provider() == "gemini" and gemini_gen.is_configured():
        return _dispatch("Gemini", gemini_call, "Groq", groq_call, on_chunk)
    if _groq_configured():
        return _dispatch("Groq", groq_call, "Gemini", gemini_call, on_chunk)
    return gemini_call(on_chunk)


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"[QUERY] provider: {HOTKEY_PROVIDER} | groq: {_groq_configured()} "
          f"| gemini: {gemini_gen.is_configured()}")
    out = generate_from_text("Reverse a linked list.")
    print("---\n" + out)
