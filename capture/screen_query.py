"""
capture/screen_query.py
Dash — Hotkey-Driven Screen Queries

Two global hotkeys (work even when Dash is not focused):

    Cmd+Shift+G  → grab the text you've currently selected on screen and ask Gemini
    Cmd+Shift+I  → drag-select a screen region; the image is sent to Gemini
    Cmd+Shift+X  → clear the rolling conversation memory (fresh context)
    Cmd Cmd      → double-tap the Cmd key alone to re-show the last answer

Both stream their answer into the same overlay used by the audio pipeline.

macOS permissions required (System Settings → Privacy & Security):
    - Accessibility        : for the global hotkey listener + simulated Cmd+C
    - Input Monitoring     : for the global hotkey listener
    - Screen Recording     : for region capture (Cmd+Shift+I)
Grant these to the terminal/app that launches `python pipeline.py`.

Selected-text capture works by briefly synthesizing Cmd+C and reading the
clipboard (there is no macOS API to read a foreign app's live selection without
copying). The previous clipboard contents are restored afterward.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
load_dotenv(_ROOT / ".env", override=True)

# Hotkeys are configurable; defaults match the README. pynput chord syntax.
HOTKEY_TEXT  = os.getenv("HOTKEY_TEXT",  "<cmd>+<shift>+g")
HOTKEY_IMAGE = os.getenv("HOTKEY_IMAGE", "<cmd>+<shift>+i")
HOTKEY_CLEAR = os.getenv("HOTKEY_CLEAR", "<cmd>+<shift>+x")

# Double-tap Cmd (macOS): re-show the previous answer. Toggle + tap window.
DOUBLE_CMD_RECALL = os.getenv("DOUBLE_CMD_RECALL", "1").strip().lower() in ("1", "true", "yes", "on")
DOUBLE_CMD_WINDOW_S = float(os.getenv("DOUBLE_CMD_WINDOW_S", "0.45"))

# Answer-history navigation: step back/forward through past answers. These are
# SWALLOWED (consumed). Ctrl+Shift+arrows are unused by macOS, so Cmd+arrows keep
# working as line start/end in every other app while Dash runs.
HOTKEY_BACK    = os.getenv("HOTKEY_BACK",    "<ctrl>+<shift>+left")
HOTKEY_FORWARD = os.getenv("HOTKEY_FORWARD", "<ctrl>+<shift>+right")

# Pin toggle: keep the overlay from auto-dismissing (read at your own pace).
HOTKEY_PIN = os.getenv("HOTKEY_PIN", "<cmd>+'")
# Full-screen screenshot → answer the question(s) in the whole screen.
HOTKEY_SCREENSHOT = os.getenv("HOTKEY_SCREENSHOT", "<cmd>+<shift>+9")
# Live provider switch (context is retained either way).
HOTKEY_PROVIDER_GROQ   = os.getenv("HOTKEY_PROVIDER_GROQ",   "<cmd>+<shift>+1")
HOTKEY_PROVIDER_GEMINI = os.getenv("HOTKEY_PROVIDER_GEMINI", "<cmd>+<shift>+2")
# Hide (and unpin) the overlay. Show the command legend.
HOTKEY_HIDE = os.getenv("HOTKEY_HIDE", "<cmd>+<shift>+h")
HOTKEY_HELP = os.getenv("HOTKEY_HELP", "<ctrl>+s")


def pretty_chord(chord: str) -> str:
    """'<cmd>+<shift>+g' → '⌘⇧G' for human-readable hotkey display."""
    sym = {"cmd": "⌘", "meta": "⌘", "win": "⌘", "shift": "⇧", "alt": "⌥",
           "option": "⌥", "ctrl": "⌃", "control": "⌃",
           "left": "←", "right": "→", "up": "↑", "down": "↓"}
    out = []
    for part in chord.split("+"):
        p = part.strip().strip("<>").lower()
        out.append(sym.get(p, p.upper() if len(p) == 1 else p))
    return "".join(out)

_IS_MAC = sys.platform == "darwin"


# ---------------------------------------------------------------------------
# Clipboard helpers (macOS)
# ---------------------------------------------------------------------------

def _pbpaste() -> str:
    try:
        out = subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=5)
        return out.stdout
    except Exception:
        return ""


def _pbcopy(text: str) -> None:
    try:
        subprocess.run(["pbcopy"], input=text, text=True, timeout=5)
    except Exception:
        pass


def _simulate_copy() -> None:
    """Synthesize Cmd+C in the frontmost app via AppleScript System Events."""
    try:
        subprocess.run(
            ["osascript", "-e",
             'tell application "System Events" to keystroke "c" using command down'],
            capture_output=True, timeout=5,
        )
    except Exception as e:
        print(f"[HOTKEY] Cmd+C simulation failed: {e}")


def get_selected_text() -> str:
    """
    Return the text currently selected in the frontmost app.

    Saves the clipboard, synthesizes Cmd+C, reads the new clipboard, then
    restores the original clipboard. Returns "" if nothing was captured.
    """
    if not _IS_MAC:
        # Non-mac fallback: just read whatever is on the clipboard.
        return _pbpaste().strip()

    # Let the user release the hotkey modifiers (Cmd+Shift) before we synthesize
    # Cmd+C, otherwise the held Shift can turn it into Cmd+Shift+C.
    time.sleep(0.25)

    saved = _pbpaste()
    # Sentinel lets us detect "copy produced nothing new".
    sentinel = "__CLUTCH_NO_SELECTION__"
    _pbcopy(sentinel)
    _simulate_copy()
    # Give the OS a moment to service the copy.
    time.sleep(0.18)
    grabbed = _pbpaste()
    # Restore the user's clipboard.
    _pbcopy(saved)

    if grabbed and grabbed != sentinel:
        return grabbed.strip()
    return ""


# ---------------------------------------------------------------------------
# Region screenshot (macOS)
# ---------------------------------------------------------------------------

def _keep_or_remove(path: str) -> None:
    """After a screenshot is answered: keep a copy in data/screenshots/<date>/
    when KEEP_SCREENSHOTS=1 (so a session can be reviewed later), then delete
    the temp file."""
    try:
        if os.getenv("KEEP_SCREENSHOTS", "1").strip().lower() in ("1", "true", "yes", "on"):
            import shutil
            from datetime import datetime
            day = datetime.now().strftime("%Y-%m-%d")
            dest_dir = _ROOT / "data" / "screenshots" / day
            dest_dir.mkdir(parents=True, exist_ok=True)
            ext = os.path.splitext(path)[1] or ".jpg"
            shutil.copy2(path, dest_dir / f"{datetime.now().strftime('%H-%M-%S')}{ext}")
    except Exception as e:
        print(f"[HOTKEY] Could not keep screenshot ({e})")
    try:
        os.remove(path)
    except OSError:
        pass


def _shrink_image(path: str) -> str:
    """Retina screenshots are 1MB+ PNGs. Downscale to at most SCREENSHOT_MAX_WIDTH
    and save as JPEG so the upload is ~5-10x smaller and uses far fewer vision
    tokens (Groq's free tier allows 8,000 tokens a minute per model)."""
    try:
        from PIL import Image
        max_w = int(os.getenv("SCREENSHOT_MAX_WIDTH", "1280"))
        im = Image.open(path)
        im = im.convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        out = path.rsplit(".", 1)[0] + ".jpg"
        im.save(out, "JPEG", quality=int(os.getenv("SCREENSHOT_JPEG_QUALITY", "82")), optimize=True)
        before, after = os.path.getsize(path), os.path.getsize(out)
        try:
            os.remove(path)
        except OSError:
            pass
        print(f"[HOTKEY] Screenshot {before // 1024}KB → {after // 1024}KB")
        return out
    except Exception as e:
        print(f"[HOTKEY] Could not shrink screenshot ({e}); sending original")
        return path


def capture_region_image() -> Optional[str]:
    """
    Interactive drag-to-select region capture via macOS `screencapture -i`.
    Returns the path to a temp PNG, or None if the user pressed Esc / it failed.
    """
    if not _IS_MAC:
        print("[HOTKEY] Region capture is macOS-only.")
        return None
    fd, path = tempfile.mkstemp(prefix="clutch_shot_", suffix=".png")
    os.close(fd)
    try:
        # -i interactive, -o no shadow, -x no capture sound.
        subprocess.run(["screencapture", "-i", "-o", "-x", path], timeout=120)
    except Exception as e:
        print(f"[HOTKEY] screencapture failed: {e}")
        return None
    # If the user cancels (Esc), screencapture leaves a 0-byte file.
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return _shrink_image(path)
    try:
        os.remove(path)
    except OSError:
        pass
    return None


def capture_fullscreen_image() -> Optional[str]:
    """
    Non-interactive capture of the WHOLE main display via `screencapture -x`.
    The overlay is excluded automatically (NSWindowSharingNone), so Dash's own
    window never obscures the question in the shot. Returns the temp PNG path.
    """
    if not _IS_MAC:
        print("[HOTKEY] Full-screen capture is macOS-only.")
        return None
    fd, path = tempfile.mkstemp(prefix="clutch_full_", suffix=".png")
    os.close(fd)
    try:
        # -x silent (no sound), -o no window shadow. Captures the main display.
        subprocess.run(["screencapture", "-x", "-o", path], timeout=30)
    except Exception as e:
        print(f"[HOTKEY] Full-screen screencapture failed: {e}")
        return None
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return _shrink_image(path)
    try:
        os.remove(path)
    except OSError:
        pass
    return None


# ---------------------------------------------------------------------------
# Hotkey chord parsing
# ---------------------------------------------------------------------------
# US-ANSI virtual keycodes (Carbon kVK_ANSI_*) for the final key of a chord.
_MAC_KEYCODES = {
    "a": 0,  "s": 1,  "d": 2,  "f": 3,  "h": 4,  "g": 5,  "z": 6,  "x": 7,
    "c": 8,  "v": 9,  "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16,
    "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "9": 25,
    "7": 26, "8": 28, "0": 29, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37,
    "j": 38, "k": 40, "n": 45, "m": 46,
    # Arrow keys (used for answer-history navigation).
    "left": 123, "right": 124, "down": 125, "up": 126,
    # Punctuation used for toggles.
    "'": 39, "quote": 39, "/": 44, "slash": 44,
}

_MOD_ALIASES = {
    "cmd": "cmd", "meta": "cmd", "win": "cmd",
    "shift": "shift",
    "alt": "alt", "option": "alt",
    "ctrl": "ctrl", "control": "ctrl",
}


def _parse_chord(chord: str):
    """
    Parse a pynput-style chord ('<cmd>+<shift>+g') into
    (frozenset_of_modifiers, mac_keycode). Returns None if unparseable.
    """
    mods = set()
    key = None
    for part in chord.lower().split("+"):
        part = part.strip().strip("<>")
        if part in _MOD_ALIASES:
            mods.add(_MOD_ALIASES[part])
        elif part in _MAC_KEYCODES:
            key = _MAC_KEYCODES[part]
        else:
            return None
    if key is None or not mods:
        return None
    return frozenset(mods), key


# ---------------------------------------------------------------------------
# Hotkey listener
# ---------------------------------------------------------------------------

def start_hotkey_listener(
    on_text_query: Callable[[str], None],
    on_image_query: Callable[[str], None],
    stop_event: threading.Event,
    on_clear: Optional[Callable[[], None]] = None,
    on_recall: Optional[Callable[[], None]] = None,
    on_back: Optional[Callable[[], None]] = None,
    on_forward: Optional[Callable[[], None]] = None,
    on_pin: Optional[Callable[[], None]] = None,
    on_screenshot: Optional[Callable[[str], None]] = None,
    on_provider_groq: Optional[Callable[[], None]] = None,
    on_provider_gemini: Optional[Callable[[], None]] = None,
    on_help: Optional[Callable[[], None]] = None,
    on_hide: Optional[Callable[[], None]] = None,
) -> None:
    """
    Blocks, running a global-hotkey listener until stop_event is set.
    Intended to run in its own daemon thread.

    - on_text_query(text): called with captured selected text.
    - on_image_query(image_path): called with a captured region PNG path.
    - on_clear(): optional — called to wipe conversation memory. When None, the
      clear hotkey is not registered (backward compatible).
    - on_recall(): optional — called when the user double-taps the Cmd key
      alone (macOS only) to re-show the previous answer.
    - on_back()/on_forward(): optional — step back/forward through the answer
      history (Cmd+Left / Cmd+Right). These chords are SWALLOWED so they don't
      also drive the browser's Back/Forward navigation (macOS only).

    On macOS this uses a raw Quartz CGEventTap comparing keycodes directly.
    (pynput crashes with SIGTRAP on modern macOS because it calls the TIS
    keyboard-layout API off the main thread — we avoid that API entirely.)
    Other platforms fall back to pynput's GlobalHotKeys.

    Each callback runs on a short-lived worker thread so a slow LLM call never
    blocks the hotkey listener.
    """

    def _run_text() -> None:
        print("[HOTKEY] Cmd+Shift+G — capturing selected text ...")
        text = get_selected_text()
        if not text:
            print("[HOTKEY] No text selected (or copy blocked by permissions).")
            return
        print(f"[HOTKEY] Selected text ({len(text)} chars): {text[:80]!r}")
        try:
            on_text_query(text)
        except Exception as e:
            print(f"[HOTKEY] text query failed: {e}")

    def _run_image() -> None:
        print("[HOTKEY] Cmd+Shift+I — select a screen region ...")
        path = capture_region_image()
        if not path:
            print("[HOTKEY] Region capture cancelled.")
            return
        try:
            on_image_query(path)
        except Exception as e:
            print(f"[HOTKEY] image query failed: {e}")
        finally:
            _keep_or_remove(path)

    def _run_clear() -> None:
        print("[HOTKEY] Cmd+Shift+X — clearing conversation memory ...")
        try:
            on_clear()
        except Exception as e:
            print(f"[HOTKEY] clear failed: {e}")

    def _run_back() -> None:
        print("[HOTKEY] Cmd+Left — previous answer ...")
        try:
            on_back()
        except Exception as e:
            print(f"[HOTKEY] back failed: {e}")

    def _run_forward() -> None:
        print("[HOTKEY] Cmd+Right — next answer ...")
        try:
            on_forward()
        except Exception as e:
            print(f"[HOTKEY] forward failed: {e}")

    def _run_pin() -> None:
        print("[HOTKEY] Cmd+' — toggling pin (no-dismiss) ...")
        try:
            on_pin()
        except Exception as e:
            print(f"[HOTKEY] pin toggle failed: {e}")

    def _run_screenshot() -> None:
        print("[HOTKEY] Cmd+Shift+9 — full-screen capture ...")
        path = capture_fullscreen_image()
        if not path:
            print("[HOTKEY] Full-screen capture failed.")
            return
        try:
            on_screenshot(path)
        except Exception as e:
            print(f"[HOTKEY] screenshot query failed: {e}")
        finally:
            _keep_or_remove(path)

    def _run_provider_groq() -> None:
        try:
            on_provider_groq()
        except Exception as e:
            print(f"[HOTKEY] provider switch failed: {e}")

    def _run_provider_gemini() -> None:
        try:
            on_provider_gemini()
        except Exception as e:
            print(f"[HOTKEY] provider switch failed: {e}")

    def _run_help() -> None:
        try:
            on_help()
        except Exception as e:
            print(f"[HOTKEY] help failed: {e}")

    def _run_hide() -> None:
        print("[HOTKEY] Cmd+Shift+H — hide overlay ...")
        try:
            on_hide()
        except Exception as e:
            print(f"[HOTKEY] hide failed: {e}")

    def _spawn(fn) -> None:
        threading.Thread(target=fn, daemon=True).start()

    # chord string → handler
    handler_map = {
        HOTKEY_TEXT:  lambda: _spawn(_run_text),
        HOTKEY_IMAGE: lambda: _spawn(_run_image),
    }
    # Only register the clear chord when a handler is supplied.
    if on_clear is not None:
        handler_map[HOTKEY_CLEAR] = lambda: _spawn(_run_clear)

    # Answer-history nav. These must be SWALLOWED so the browser doesn't also
    # navigate Back/Forward when the user steps through past answers.
    consume_chords: set = set()
    if on_back is not None:
        handler_map[HOTKEY_BACK] = lambda: _spawn(_run_back)
        consume_chords.add(HOTKEY_BACK)
    if on_forward is not None:
        handler_map[HOTKEY_FORWARD] = lambda: _spawn(_run_forward)
        consume_chords.add(HOTKEY_FORWARD)
    # Pin toggle + full-screen screenshot — swallow so ' isn't typed and 9 doesn't
    # reach the app.
    if on_pin is not None:
        handler_map[HOTKEY_PIN] = lambda: _spawn(_run_pin)
        consume_chords.add(HOTKEY_PIN)
    if on_screenshot is not None:
        handler_map[HOTKEY_SCREENSHOT] = lambda: _spawn(_run_screenshot)
        consume_chords.add(HOTKEY_SCREENSHOT)
    # Provider switch — swallow so 1/2 don't reach the app.
    if on_provider_groq is not None:
        handler_map[HOTKEY_PROVIDER_GROQ] = lambda: _spawn(_run_provider_groq)
        consume_chords.add(HOTKEY_PROVIDER_GROQ)
    if on_provider_gemini is not None:
        handler_map[HOTKEY_PROVIDER_GEMINI] = lambda: _spawn(_run_provider_gemini)
        consume_chords.add(HOTKEY_PROVIDER_GEMINI)
    if on_help is not None:
        handler_map[HOTKEY_HELP] = lambda: _spawn(_run_help)
        consume_chords.add(HOTKEY_HELP)
    if on_hide is not None:
        handler_map[HOTKEY_HIDE] = lambda: _spawn(_run_hide)
        consume_chords.add(HOTKEY_HIDE)

    if not DOUBLE_CMD_RECALL:
        on_recall = None

    _clear_note  = f" | clear: {HOTKEY_CLEAR}" if on_clear is not None else ""
    _recall_note = " | recall: double-tap Cmd" if (on_recall is not None and _IS_MAC) else ""
    _nav_note    = f" | history: {HOTKEY_BACK}/{HOTKEY_FORWARD}" if (on_back and _IS_MAC) else ""
    _pin_note    = f" | pin: {HOTKEY_PIN}" if (on_pin is not None and _IS_MAC) else ""
    _shot_note   = f" | fullscreen: {HOTKEY_SCREENSHOT}" if (on_screenshot is not None and _IS_MAC) else ""
    _prov_note   = f" | provider: {HOTKEY_PROVIDER_GROQ}=Groq {HOTKEY_PROVIDER_GEMINI}=Gemini" if (on_provider_groq and _IS_MAC) else ""
    print(f"[HOTKEY] Listening — text: {HOTKEY_TEXT} | image: {HOTKEY_IMAGE}"
          f"{_clear_note}{_recall_note}{_nav_note}{_pin_note}{_shot_note}{_prov_note}")

    if _IS_MAC:
        _run_quartz_listener(handler_map, stop_event, on_recall=on_recall,
                             consume_chords=consume_chords)
    else:
        if on_recall is not None:
            print("[HOTKEY] Double-tap-Cmd recall is macOS-only — skipping.")
        _run_pynput_listener(handler_map, stop_event)


def _run_quartz_listener(handler_map: dict, stop_event: threading.Event,
                         on_recall: Optional[Callable[[], None]] = None,
                         consume_chords: Optional[set] = None) -> None:
    """
    macOS: CGEventTap on keyDown, matching raw keycodes + modifier flags. Runs
    its own CFRunLoop in this thread; polls stop_event via a timed run-loop so
    shutdown stays responsive.

    Chords in `consume_chords` are SWALLOWED (the keystroke never reaches the
    focused app) — needed for Cmd+Left/Right so the browser doesn't navigate.
    """
    try:
        import Quartz
    except Exception as e:
        print(f"[HOTKEY] Quartz (pyobjc) unavailable ({e}); hotkeys disabled.")
        return

    # (mods_frozenset, keycode) → handler
    parsed: dict = {}
    consume_keys: set = set()
    for chord, handler in handler_map.items():
        p = _parse_chord(chord)
        if p is None:
            print(f"[HOTKEY] Could not parse chord '{chord}' — skipping it.")
            continue
        parsed[p] = handler
        if consume_chords and chord in consume_chords:
            consume_keys.add(p)
    if not parsed:
        print("[HOTKEY] No valid chords; hotkeys disabled.")
        return

    _FLAG_FOR_MOD = {
        "cmd":   Quartz.kCGEventFlagMaskCommand,
        "shift": Quartz.kCGEventFlagMaskShift,
        "alt":   Quartz.kCGEventFlagMaskAlternate,
        "ctrl":  Quartz.kCGEventFlagMaskControl,
    }
    _ALL_MOD_FLAGS = (Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskShift |
                      Quartz.kCGEventFlagMaskAlternate | Quartz.kCGEventFlagMaskControl)

    last_fired = {}   # debounce per chord

    # Double-tap-Cmd recall state. Cmd presses arrive as FlagsChanged events
    # (left Cmd = 55, right Cmd = 54). Any real keyDown cancels a pending tap
    # so Cmd+C → Cmd+V in quick succession never false-fires.
    _CMD_KEYCODES = (54, 55)
    _recall_state = {"last_cmd": 0.0, "fired": 0.0}

    def _tap_callback(_proxy, type_, event, _refcon):
        try:
            if type_ == Quartz.kCGEventKeyDown:
                # Any real keypress cancels a pending double-Cmd.
                _recall_state["last_cmd"] = 0.0
                keycode = Quartz.CGEventGetIntegerValueField(
                    event, Quartz.kCGKeyboardEventKeycode)
                flags = Quartz.CGEventGetFlags(event) & _ALL_MOD_FLAGS
                autorepeat = Quartz.CGEventGetIntegerValueField(
                    event, Quartz.kCGKeyboardEventAutorepeat)
                for (mods, kc), handler in parsed.items():
                    if kc != keycode:
                        continue
                    want = 0
                    for m in mods:
                        want |= _FLAG_FOR_MOD[m]
                    if flags == want:
                        # Fire once per press (skip auto-repeats), but if this is
                        # a consume chord, swallow every repeat too so the browser
                        # never sees Cmd+Left/Right.
                        if not autorepeat:
                            now = time.monotonic()
                            if now - last_fired.get((mods, kc), 0.0) > 0.4:
                                last_fired[(mods, kc)] = now
                                handler()
                        if (mods, kc) in consume_keys:
                            return None   # swallow — don't reach the focused app
                        return event
                return event
            elif type_ == Quartz.kCGEventFlagsChanged and on_recall is not None:
                keycode = Quartz.CGEventGetIntegerValueField(
                    event, Quartz.kCGKeyboardEventKeycode)
                if keycode in _CMD_KEYCODES:
                    flags = Quartz.CGEventGetFlags(event) & _ALL_MOD_FLAGS
                    # Count only the PRESS of Cmd with no other modifiers held.
                    if flags == Quartz.kCGEventFlagMaskCommand:
                        now = time.monotonic()
                        if (now - _recall_state["last_cmd"] < DOUBLE_CMD_WINDOW_S
                                and now - _recall_state["fired"] > 1.0):
                            _recall_state["fired"] = now
                            _recall_state["last_cmd"] = 0.0
                            print("[HOTKEY] Double-tap Cmd — recalling last answer ...")
                            threading.Thread(target=on_recall, daemon=True).start()
                        else:
                            _recall_state["last_cmd"] = now
            elif type_ in (Quartz.kCGEventTapDisabledByTimeout,
                           Quartz.kCGEventTapDisabledByUserInput):
                # macOS disables slow taps — re-enable ours.
                Quartz.CGEventTapEnable(tap, True)
        except Exception as e:
            print(f"[HOTKEY] tap callback error: {e}")
        return event   # default: pass the event through untouched

    event_mask = Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
    if on_recall is not None:
        event_mask |= Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)

    # Default (not listen-only) tap so we can SWALLOW the history-nav chords;
    # every other event is returned untouched, so normal typing is unaffected.
    tap_option = (Quartz.kCGEventTapOptionDefault if consume_keys
                  else Quartz.kCGEventTapOptionListenOnly)
    tap = Quartz.CGEventTapCreate(
        Quartz.kCGSessionEventTap,
        Quartz.kCGHeadInsertEventTap,
        tap_option,
        event_mask,
        _tap_callback,
        None,
    )
    if tap is None:
        print("[HOTKEY] ⚠️  Could not create event tap — missing permission.")
        print("[HOTKEY]    Grant Input Monitoring (and Accessibility) to your "
              "terminal in System Settings → Privacy & Security, then restart.")
        return

    source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
    loop = Quartz.CFRunLoopGetCurrent()
    Quartz.CFRunLoopAddSource(loop, source, Quartz.kCFRunLoopDefaultMode)
    Quartz.CGEventTapEnable(tap, True)
    print("[HOTKEY] Quartz event tap active ✓")

    # Timed run-loop slices keep us responsive to stop_event.
    while not stop_event.is_set():
        Quartz.CFRunLoopRunInMode(Quartz.kCFRunLoopDefaultMode, 0.25, False)

    Quartz.CGEventTapEnable(tap, False)
    Quartz.CFRunLoopRemoveSource(loop, source, Quartz.kCFRunLoopDefaultMode)


def _run_pynput_listener(handler_map: dict, stop_event: threading.Event) -> None:
    """Non-macOS fallback: pynput GlobalHotKeys."""
    try:
        from pynput import keyboard
    except Exception as e:
        print(f"[HOTKEY] pynput unavailable ({e}); hotkeys disabled.")
        return
    try:
        with keyboard.GlobalHotKeys(handler_map) as listener:
            while not stop_event.is_set():
                stop_event.wait(0.5)
            listener.stop()
    except Exception as e:
        print(f"[HOTKEY] Listener error: {e}")


# ---------------------------------------------------------------------------
# Standalone test: python capture/screen_query.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Select some text in another app, then press Cmd+Shift+G. Ctrl+C to quit.")
    _stop = threading.Event()

    def _t(text: str) -> None:
        print(f"\n>>> TEXT QUERY:\n{text}\n")

    def _i(path: str) -> None:
        print(f"\n>>> IMAGE QUERY: {path} ({os.path.getsize(path)} bytes)\n")

    try:
        start_hotkey_listener(_t, _i, _stop)
    except KeyboardInterrupt:
        _stop.set()
