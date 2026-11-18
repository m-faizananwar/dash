"""
pipeline.py
Dash — Main Entry Point

Initializes all modules, starts the audio capture thread, and processes
transcripts in a loop. This is what the user runs to start the system.

Usage:
    python pipeline.py

Keyboard Interrupt (Ctrl+C) cleanly stops the audio thread and exits.
"""

import os
import sys
import signal
import threading
from pathlib import Path

# Avoid noisy tokenizers fork warning in threaded flow.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Must import QApplication before anything else Qt-related
from PyQt5.QtWidgets import QApplication

# Load env from project root (works even if cwd is not the repo)
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env", override=True)

# Project imports
from classifier.predict import predict
from rag.retriever import retrieve, retrieve_resume, verify_collection_exists

from llm.hint_gen import generate_hint
from llm import session_log
from llm import gemini_gen, memory, query_gen
import question_log
from audio.capture import start_capture
from capture.screen_query import start_hotkey_listener
from ui.overlay import HintOverlay

# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------
overlay: HintOverlay = None
stop_event: threading.Event = threading.Event()

# Answer history queue — every answer shown (spoken or hotkey) is appended here
# so the user can step back/forward with Cmd+Left / Cmd+Right. The cursor points
# at the currently-displayed answer; new answers reset it to the newest.
_answer_history: list = []
_history_cursor: int = -1
_history_lock = threading.Lock()
_pinned: bool = False   # Cmd+' toggles no-auto-dismiss mode


def _record_answer(answer: str, question: str = "") -> None:
    """Append a freshly-generated answer and point the cursor at it (newest)."""
    global _history_cursor
    if not (answer or "").strip():
        return
    with _history_lock:
        _answer_history.append((question or "", answer))
        # Bound it so a very long interview doesn't grow unbounded.
        if len(_answer_history) > 100:
            del _answer_history[0]
        _history_cursor = len(_answer_history) - 1


def _show_history_at(cursor: int) -> None:
    """Display the answer at `cursor`, with a position marker when navigating."""
    with _history_lock:
        n = len(_answer_history)
        if n == 0:
            overlay.replace_signal.emit("No answers yet.")
            return
        cursor = max(0, min(cursor, n - 1))
        question, answer = _answer_history[cursor]
        pos = f"{cursor + 1} / {n}"
    # Navigation REPLACES the view (single card); the position shows as a chip.
    overlay.history_signal.emit(pos, question, answer)


# ---------------------------------------------------------------------------
# Transcript callback — runs in audio worker thread
# ---------------------------------------------------------------------------

MIN_CLASSIFIER_CONFIDENCE = float(os.getenv("MIN_CLASSIFIER_CONFIDENCE", "65"))

# Coalesce back-to-back questions. The VAD splits a long question into several
# transcripts (natural pauses). We hold the merge flush while the interviewer is
# STILL SPEAKING (speech-start events) and only answer after they've been quiet
# for MERGE_WINDOW_SECONDS. This captures the whole question, however long.
MERGE_WINDOW_SECONDS = float(os.getenv("MERGE_WINDOW_SECONDS", "1.0"))
# When the last words sound unfinished ("... normalization, and"), wait longer.
MERGE_INCOMPLETE_SECONDS = float(os.getenv("MERGE_INCOMPLETE_SECONDS", "2.4"))
_DANGLING = {"and", "or", "but", "so", "because", "like", "the", "a", "an", "to",
             "of", "with", "for", "in", "on", "is", "are", "versus", "vs", "then", "if"}
_t_speech_end = 0.0   # when the interviewer last stopped talking (perf_counter)


def _sounds_unfinished(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    if t.endswith((",", "-", "…")):
        return True
    last = t.rstrip(".?!").split()[-1] if t.rstrip(".?!").split() else ""
    return last in _DANGLING and not t.endswith(("?", "."))


def _log_timing(**parts) -> None:
    """Print a per-question timing breakdown and append it to data/timings.csv."""
    line = " · ".join(f"{k} {v:.0f}ms" if isinstance(v, (int, float)) else f"{k} {v}"
                      for k, v in parts.items())
    print(f"[TIMING] {line}")
    try:
        from datetime import datetime
        from pathlib import Path
        f = Path(__file__).resolve().parent / "data" / "timings.csv"
        new_file = not f.exists()
        with f.open("a", encoding="utf-8") as fh:
            if new_file:
                fh.write("time,details\n")
            fh.write(f'{datetime.now().isoformat(timespec="seconds")},"{line}"\n')
    except Exception:
        pass
_pending_lock = threading.Lock()
_pending_text: list = []
_pending_timer: threading.Timer = None
_speech_active = False   # True while the mic is currently hearing speech


def _arm_merge_timer_locked() -> None:
    """(Re)start the quiet-gap timer. Caller must hold _pending_lock."""
    global _pending_timer
    if _pending_timer is not None:
        _pending_timer.cancel()
    last = _pending_text[-1] if _pending_text else ""
    wait = MERGE_INCOMPLETE_SECONDS if _sounds_unfinished(last) else MERGE_WINDOW_SECONDS
    _pending_timer = threading.Timer(wait, _flush_pending)
    _pending_timer.daemon = True
    _pending_timer.start()


def on_speech_start() -> None:
    """Interviewer began speaking → HOLD the flush (they're not done yet)."""
    global _speech_active, _pending_timer
    if overlay is not None:
        overlay.status_signal.emit("listening")
    with _pending_lock:
        _speech_active = True
        if _pending_timer is not None:
            _pending_timer.cancel()
            _pending_timer = None


def on_speech_end() -> None:
    """An utterance finished → start the quiet-gap countdown to flush."""
    global _speech_active, _t_speech_end
    import time as _t
    _t_speech_end = _t.perf_counter()
    if overlay is not None:
        overlay.status_signal.emit("transcribing")
    with _pending_lock:
        _speech_active = False
        _arm_merge_timer_locked()


def on_transcript(text: str) -> None:
    """Buffer a transcript part; the flush is driven by speech start/end."""
    text = (text or "").strip()
    if not text:
        return
    with _pending_lock:
        _pending_text.append(text)
        n = len(_pending_text)
    print(f"[MERGE] Buffered part {n}: '{text[:60]}'")


def _flush_pending() -> None:
    """Merge buffered transcripts and process them as one question."""
    global _pending_timer
    with _pending_lock:
        if _speech_active:
            # Still talking — wait for them to finish before answering.
            _arm_merge_timer_locked()
            return
        merged = " ".join(t for t in _pending_text if t).strip()
        parts = len(_pending_text)
        _pending_text.clear()
        _pending_timer = None
    if not merged:
        return
    if parts > 1:
        print(f"[MERGE] Combined {parts} parts → '{merged[:90]}'")
    _process_question(merged)


def _process_question(text: str) -> None:
    """
    Pipeline:
        1. Classify → technical_question | personal_behavioral | noise
        2. noise → skip
        3. confidence < floor → skip
        4. technical_question → CS notes retrieval → structured 4-line hint (streamed)
        5. personal_behavioral → resume retrieval → OPEN/DETAIL/CLOSE scaffold (streamed)
        6. Stream tokens to overlay in real time; emit final formatted hint when done
    """
    import time as _t
    t_start = _t.perf_counter()
    waited = (t_start - _t_speech_end) * 1000 if _t_speech_end else 0
    try:
        from audio import capture as _cap
        asr = getattr(_cap, "LAST_ASR", {}) or {}
    except Exception:
        asr = {}
    try:
        label, confidence = predict(text)
        t_cls = _t.perf_counter()
        print(f"[CLASSIFY] {label} ({confidence:.1f}%) | '{text[:80]}'")

        # Noise = background speech, filler, candidate's own answers
        if label == "noise":
            print("[CLASSIFY] Skipping — noise.")
            overlay.status_signal.emit("ready")
            return

        # Confidence gate
        if confidence < MIN_CLASSIFIER_CONFIDENCE:
            print(f"[CLASSIFY] Skipping — confidence {confidence:.1f}% < {MIN_CLASSIFIER_CONFIDENCE}%.")
            overlay.status_signal.emit("ready")
            return

        # Passed noise + confidence gates → this is a real interview question.
        # Log the clean question (garbage already filtered out by the classifier).
        question_log.log_question(text, qtype=label, source="audio", confidence=confidence)
        overlay.question_signal.emit(text, "voice")
        overlay.status_signal.emit("thinking")

        # Route retrieval by question type
        if label == "personal_behavioral":
            try:
                chunks = retrieve_resume(text, k=5)
            except Exception as e:
                print(f"[RETRIEVE] Warning: {e}")
                chunks = []
        else:
            try:
                chunks = retrieve(text, k=3)
                print(f"[RETRIEVE] {len(chunks)} chunk(s).")
            except RuntimeError as e:
                print(f"[RETRIEVE] Warning: {e}. Proceeding without context.")
                chunks = []

        t_ret = _t.perf_counter()
        first_tok = []

        # Stream tokens to overlay as they arrive, then emit final formatted hint
        def _stream_chunk(partial: str):
            if not first_tok:
                first_tok.append(_t.perf_counter())
            overlay.stream_signal.emit(partial)

        hint = generate_hint(text, chunks, question_type=label, on_chunk=_stream_chunk)
        t_done = _t.perf_counter()
        _log_timing(
            speech_end_to_start=waited,
            transcribe=f'{asr.get("ms", 0):.0f}ms ({asr.get("provider", "?")})',
            classify=(t_cls - t_start) * 1000,
            retrieve=(t_ret - t_cls) * 1000,
            first_word=((first_tok[0] if first_tok else t_done) - t_ret) * 1000,
            answer_total=(t_done - t_ret) * 1000,
            speech_end_to_first_word=((first_tok[0] if first_tok else t_done) - _t_speech_end) * 1000
            if _t_speech_end else 0,
        )
        print(f"[HINT]\n{hint}")

        # Remember this turn so follow-up questions (spoken or via hotkey) have context.
        memory.add_turn(text, hint, source="audio")
        session_log.log_turn(text, hint, source="audio")
        _record_answer(hint, text)

        # Final emit: switches overlay from plain streaming text to formatted HTML
        overlay.hint_signal.emit(hint)

    except Exception as e:
        print(f"[PIPELINE] Error: {e}")
        overlay.status_signal.emit("error")


# ---------------------------------------------------------------------------
# Hotkey query callbacks — run in short-lived worker threads
# ---------------------------------------------------------------------------

def _run_gemini_query(question_label: str, generate, image_ctx=None) -> None:
    """
    Shared flow for hotkey queries: stream output into the overlay, emit the
    final hint, and record the turn in memory.

    `generate(on_chunk)` performs the actual LLM call and returns the answer.
    `image_ctx`, when given as (b64, mime), records a SCREENSHOT turn (so later
    screenshots keep visual context) instead of a plain text turn.
    """
    if not query_gen.is_configured():
        msg = "No LLM key set. Add GROQ_API_KEY or GEMINI_API_KEY to .env for hotkey queries."
        print(f"[HOTKEY] {msg}")
        overlay.replace_signal.emit(msg)
        return
    try:
        def _stream_chunk(partial: str):
            overlay.stream_signal.emit(partial)

        src = "screen" if image_ctx is not None or question_label.endswith(":") else "text"
        overlay.question_signal.emit(question_label.rstrip(":") if src == "text" else
                                     ("Screen region" if "region" in question_label.lower() else "Full screen"), src)
        overlay.status_signal.emit("thinking")
        import time as _t
        _t0 = _t.perf_counter()
        answer = generate(_stream_chunk)
        _log_timing(hotkey=src, answer_total=(_t.perf_counter() - _t0) * 1000)
        print(f"[HOTKEY] Answer:\n{answer}")
        if image_ctx is not None:
            memory.add_image_turn(answer, image_ctx[0], image_ctx[1], question=question_label)
        else:
            memory.add_turn(question_label, answer, source="hotkey")
        session_log.log_turn(question_label, answer, source="hotkey")
        _record_answer(answer, question_label)
        overlay.hint_signal.emit(answer)
    except Exception as e:
        print(f"[HOTKEY] Query failed: {e}")
        overlay.status_signal.emit("error")
        overlay.replace_signal.emit(f"Query failed: {e}")


def _read_image_b64(image_path: str):
    """Read an image file → (base64, mime). Returns (None, None) on failure."""
    import base64
    from pathlib import Path
    try:
        p = Path(image_path)
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        return b64, mime
    except Exception as e:
        print(f"[HOTKEY] Could not read image: {e}")
        return None, None


def on_text_query(text: str) -> None:
    """Cmd+Shift+G: answer about the user's selected text (Groq-first)."""
    question_log.log_question(text, qtype="selected-text", source="text")
    _run_gemini_query(
        text,
        lambda cb: query_gen.generate_from_text(text, on_chunk=cb),
    )


def on_image_query(image_path: str) -> None:
    """Cmd+Shift+I: answer about a captured screen region (Groq-first)."""
    b64, mime = _read_image_b64(image_path)
    _run_gemini_query(
        "Screen region:",
        lambda cb: query_gen.generate_from_image(image_path, on_chunk=cb),
        image_ctx=(b64, mime) if b64 else None,
    )


def on_screenshot_query(image_path: str) -> None:
    """Cmd+Shift+9: answer the question(s) in a full-screen screenshot."""
    b64, mime = _read_image_b64(image_path)
    _run_gemini_query(
        "Full screen:",
        lambda cb: query_gen.generate_from_image(image_path, on_chunk=cb),
        image_ctx=(b64, mime) if b64 else None,
    )


def on_toggle_pin() -> None:
    """Cmd+': toggle the overlay's no-dismiss (pinned) mode."""
    global _pinned
    _pinned = not _pinned
    overlay.pin_signal.emit(_pinned)
    print(f"[UI] Pin mode: {'ON (no auto-dismiss)' if _pinned else 'OFF'}")


def _switch_provider(name: str) -> None:
    """Flip the live LLM provider. All context (text + images) is retained."""
    from llm import runtime
    active = runtime.set_provider(name)
    label = "Gemini" if active == "gemini" else "Groq"
    print(f"[LLM] Provider switched → {label}")
    overlay.model_signal.emit(os.getenv("GEMINI_MODEL", "gemini") if active == "gemini"
                              else os.getenv("LLM_MODEL", "openai/gpt-oss-120b"))
    overlay.replace_signal.emit(f"Switched to **{label}**. Context kept.")


def on_provider_groq() -> None:
    """Cmd+Shift+1: use Groq (fast)."""
    _switch_provider("groq")


def on_provider_gemini() -> None:
    """Cmd+Shift+2: use Gemini (stronger)."""
    _switch_provider("gemini")


def build_commands_legend() -> str:
    """A readable list of every hotkey, shown in the overlay (startup + Cmd+Shift+H)."""
    import capture.screen_query as sq
    pc = sq.pretty_chord
    from llm import runtime
    active = "Gemini" if runtime.get_provider() == "gemini" else "Groq"
    lines = [
        "**⚡ Dash — Commands**",
        "",
        f"**{pc(sq.HOTKEY_TEXT)}** — answer selected text",
        f"**{pc(sq.HOTKEY_IMAGE)}** — answer a screen region",
        f"**{pc(sq.HOTKEY_SCREENSHOT)}** — answer the whole screen",
        f"**{pc(sq.HOTKEY_PIN)}** — pin / unpin (no auto-dismiss)",
        f"**{pc(sq.HOTKEY_PROVIDER_GROQ)}** Groq  ·  **{pc(sq.HOTKEY_PROVIDER_GEMINI)}** Gemini   (now: {active})",
        f"**{pc(sq.HOTKEY_BACK)} / {pc(sq.HOTKEY_FORWARD)}** — older / newer answer",
        f"**double-tap ⌘** — newest answer",
        f"**{pc(sq.HOTKEY_HIDE)}** — hide overlay   ·   **{pc(sq.HOTKEY_HELP)}** — this help",
        f"**{pc(sq.HOTKEY_CLEAR)}** — clear memory",
        "",
        "Drag the header to move. Spoken questions are answered automatically.",
    ]
    return "\n".join(lines)


def on_show_help() -> None:
    """Ctrl+S: show the command legend in the overlay."""
    overlay.replace_signal.emit(build_commands_legend())


def on_hide_overlay() -> None:
    """Cmd+Shift+H: unpin and hide the overlay."""
    overlay.hide_signal.emit()


def on_clear_memory() -> None:
    """Cmd+Shift+X: wipe rolling conversation memory + answer history."""
    global _history_cursor
    memory.clear()
    with _history_lock:
        _answer_history.clear()
        _history_cursor = -1
    overlay.replace_signal.emit("Memory cleared — fresh context.")


def on_recall_last() -> None:
    """Double-tap Cmd: jump to and re-show the newest answer."""
    global _history_cursor
    with _history_lock:
        if _answer_history:
            _history_cursor = len(_answer_history) - 1
            question, answer = _answer_history[_history_cursor]
            pos = f"{_history_cursor + 1} / {len(_answer_history)}"
        else:
            answer = None
    if answer is not None:
        overlay.history_signal.emit(pos, question, answer)
    else:
        # Fall back to persisted memory (e.g. right after an app restart).
        turns = memory.get_turns()
        overlay.replace_signal.emit(turns[-1].answer if turns else "Nothing to recall yet.")


def on_history_back() -> None:
    """Cmd+Left: step to the previous (older) answer in the queue."""
    global _history_cursor
    with _history_lock:
        if not _answer_history:
            target = None
        else:
            _history_cursor = max(0, _history_cursor - 1)
            target = _history_cursor
    if target is not None:
        _show_history_at(target)
    else:
        overlay.replace_signal.emit("No answers yet.")


def on_history_forward() -> None:
    """Cmd+Right: step to the next (newer) answer in the queue."""
    global _history_cursor
    with _history_lock:
        if not _answer_history:
            target = None
        else:
            _history_cursor = min(len(_answer_history) - 1, _history_cursor + 1)
            target = _history_cursor
    if target is not None:
        _show_history_at(target)
    else:
        overlay.replace_signal.emit("No answers yet.")






# ---------------------------------------------------------------------------
# Signal handler for clean Ctrl+C shutdown
# ---------------------------------------------------------------------------

def _handle_sigint(sig, frame):
    print("\n[PIPELINE] Ctrl+C received. Shutting down ...")
    stop_event.set()
    QApplication.quit()


# ---------------------------------------------------------------------------
# Startup checks
# ---------------------------------------------------------------------------

def _check_prerequisites() -> bool:
    """
    Verifies that:
    - GROQ_API_KEY is set
    - models/question_clf.pkl exists
    - ChromaDB collection exists
    Returns True if all checks pass, False otherwise.
    """
    all_ok = True

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key or groq_key == "your_groq_api_key_here":
        print("[PIPELINE] ⚠️  WARNING: GROQ_API_KEY not set. Will use Ollama fallback.")

    model_file = Path(os.getenv("MODELS_PATH", "./models")) / "question_clf.pkl"
    if not model_file.exists():
        print(f"[PIPELINE] ❌ ERROR: Classifier model not found at {model_file}.")
        print("[PIPELINE]    Run: python classifier/train.py")
        all_ok = False

    if not verify_collection_exists():
        print("[PIPELINE] ⚠️  WARNING: ChromaDB collection 'clutch_notes' not found.")
        print("[PIPELINE]    The system will work but without note context.")
        print("[PIPELINE]    Run: python ingest/ingest.py  (after dropping files in data/)")

    return all_ok


def _audio_worker(callback, stop_event) -> None:
    """Runs capture in a thread; prints errors instead of failing silently."""
    try:
        start_capture(callback, stop_event,
                      on_speech_start=on_speech_start,
                      on_speech_end=on_speech_end)
    except Exception as e:
        import traceback
        print(f"\n[AUDIO] Capture failed: {e}")
        traceback.print_exc()
        print(
            "\n[AUDIO] List inputs:  python audio/capture.py --list-devices\n"
            "[AUDIO] For Meet/browser audio use a loopback device; set CLUTCH_INPUT_DEVICE in .env.\n"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global overlay

    print("=" * 65)
    print("  ⚡ Dash — dash through the interview")
    print("     real-time interview copilot")
    print("=" * 65)
    print("  [PRO TIP] To make the overlay 100% invisible to the interviewer,")
    print("            share a specific Window (e.g. Chrome, VSCode) in Zoom/")
    print("            Google Meet instead of sharing your 'Entire Screen'.")
    print("            The overlay will float on top of your screen but will")
    print("            not be captured by the meeting software.")
    print("=" * 65)

    # Init Qt application
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    # Create overlay
    overlay = HintOverlay()

    # Show the command legend on startup so all shortcuts are visible.
    overlay.show_single(build_commands_legend())

    # Run prerequisite checks
    print("\n[PIPELINE] Checking prerequisites ...")
    if not _check_prerequisites():
        print("[PIPELINE] ❌ Cannot start — fix errors above first.")
        sys.exit(1)
    print("[PIPELINE] Prerequisites OK ✓")

    # Register Ctrl+C handler
    signal.signal(signal.SIGINT, _handle_sigint)

    # ── Parallel model pre-warming ──────────────────────────────────────────
    # Audio thread loads Whisper (~3-5s). Meanwhile we load the classifier,
    # MiniLM embedder, and ChromaDB in a second thread so everything is hot
    # by the time the first question is transcribed.

    def _prewarm():
        import time
        t0 = time.perf_counter()
        print("[PREWARM] Loading classifier + embedder ...")
        try:
            predict("binary search tree")          # warms classifier + its MiniLM copy
        except Exception as e:
            print(f"[PREWARM] Classifier warm-up failed: {e}")

        print("[PREWARM] Loading RAG embedder + ChromaDB ...")
        try:
            retrieve("binary search tree", k=1)    # warms RAG embedder + ChromaDB
        except Exception as e:
            print(f"[PREWARM] RAG warm-up failed (collection may not exist yet): {e}")

        try:
            retrieve_resume("tell me about yourself", k=1)
            from rag.retriever import _get_reranker
            _get_reranker()                         # cross-encoder used on every technical question
        except Exception as e:
            print(f"[PREWARM] Reranker warm-up failed: {e}")
        try:
            import requests
            requests.get("https://api.groq.com/openai/v1/models", timeout=5,
                         headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY', '')}"})
        except Exception:
            pass                                    # just opens DNS/TLS so the first call is quick

        elapsed = (time.perf_counter() - t0) * 1000
        print(f"[PREWARM] All models hot in {elapsed:.0f}ms ✓")

    prewarm_thread = threading.Thread(target=_prewarm, daemon=True, name="PrewarmThread")

    # Start audio capture in a daemon thread
    print("\n[PIPELINE] Starting audio capture + model pre-warming ...")
    audio_thread = threading.Thread(
        target=_audio_worker,
        args=(on_transcript, stop_event),
        daemon=True,
        name="AudioCaptureThread",
    )
    audio_thread.start()
    prewarm_thread.start()
    print("[PIPELINE] Audio + prewarm threads started ✓")

    # Start global hotkey listener for on-demand screen queries.
    if query_gen.is_configured():
        hotkey_thread = threading.Thread(
            target=start_hotkey_listener,
            args=(on_text_query, on_image_query, stop_event, on_clear_memory),
            kwargs={
                "on_recall": on_recall_last,
                "on_back": on_history_back,
                "on_forward": on_history_forward,
                "on_pin": on_toggle_pin,
                "on_screenshot": on_screenshot_query,
                "on_provider_groq": on_provider_groq,
                "on_provider_gemini": on_provider_gemini,
                "on_help": on_show_help,
                "on_hide": on_hide_overlay,
            },
            daemon=True,
            name="HotkeyThread",
        )
        hotkey_thread.start()
        print("[PIPELINE] Hotkey listener started ✓ "
              "(Cmd+Shift+G = selected text, Cmd+Shift+I = screen region, "
              "Cmd+Shift+9 = full screen, Cmd+' = pin/unpin, "
              "Cmd+Shift+1 = Groq, Cmd+Shift+2 = Gemini, Cmd+Shift+H = help, "
              "Cmd+Shift+X = clear memory, double-tap Cmd = newest answer, "
              "Cmd+Left/Right = older/newer answer)")
    else:
        print("[PIPELINE] ⚠️  No GROQ_API_KEY or GEMINI_API_KEY — hotkey screen queries disabled.")

    print("[PIPELINE] Listening for technical questions ... (Ctrl+C to stop)\n")

    # Enter Qt event loop (blocks until quit)
    exit_code = app.exec_()

    # Clean shutdown
    stop_event.set()
    audio_thread.join(timeout=5)
    print("[PIPELINE] Dash stopped.")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
