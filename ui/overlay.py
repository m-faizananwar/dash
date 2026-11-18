"""
ui/overlay.py
Dash — PyQt5 Transparent Hint Overlay

Key properties:
  - Frameless, transparent, always-on-top
  - NEVER steals keyboard focus
  - On macOS: NSWindowSharingNone → invisible to Zoom/Meet screen capture
    while remaining visible to the local user
  - Auto-hides after HINT_DISPLAY_SECONDS

Usage (from pipeline.py):
    app = QApplication(sys.argv)
    overlay = HintOverlay()
    # From any thread:
    overlay.hint_signal.emit("- Hint 1\\n- Hint 2\\n- Hint 3")
"""

import os
import sys
import ctypes
import ctypes.util
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv()

from PyQt5.QtCore import Qt, QTimer, QRectF, pyqtSignal
from PyQt5.QtGui import QColor, QPen, QPainter, QPainterPath
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QFrame,
    QScrollArea, QPushButton,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HINT_DISPLAY_MS = int(os.getenv("HINT_DISPLAY_SECONDS", "12")) * 1000
OVERLAY_DEMO_MODE = os.getenv("OVERLAY_DEMO_MODE", "0").strip().lower() in ("1", "true", "yes", "on")
# How many recent answers to keep in the scrollable conversation view. Answers
# stack newest-at-bottom; you can scroll UP to see previous ones. The window only
# shows what fits on screen — the rest is reachable by scrolling.
OVERLAY_MAX_CARDS = max(1, int(os.getenv("OVERLAY_MAX_CARDS", "12")))

WINDOW_WIDTH    = 480
EDGE_INSET      = 20
BORDER_RADIUS   = 18

# ── Operations-console theme: graphite surfaces, one indigo accent, and
#    status colours used only for live state (never decoration). ────────────
BG_COLOR        = QColor(12, 13, 16, 246)      # graphite #0c0d10
BORDER_COLOR    = QColor(255, 255, 255, 22)    # soft hairline

TEXT_PRIMARY    = "#ececf1"
TEXT_MUTED      = "#a3a6b3"
TEXT_DIM        = "#6b6f7c"
ACCENT_HEX      = "#8b9dff"                     # indigo accent
STRONG_HEX      = "#ffffff"

CARD_BG         = "rgba(255,255,255,0.035)"
CARD_BORDER     = "rgba(255,255,255,0.07)"
CARD_RADIUS     = 12
CODE_BG         = "#08090b"
CODE_BORDER     = "rgba(255,255,255,0.08)"
INLINE_CODE_BG  = "rgba(139,157,255,0.12)"
BADGE_BG        = "rgba(255,255,255,0.05)"
DIVIDER         = "rgba(255,255,255,0.06)"

STATUS_STYLE = {
    # state: (label, dot colour)
    "ready":        ("Ready",         "#6b6f7c"),
    "listening":    ("Listening",     "#34d399"),
    "transcribing": ("Transcribing",  "#fbbf24"),
    "thinking":     ("Answering",     "#8b9dff"),
    "error":        ("Error",         "#f87171"),
}

FONT_STACK      = (
    "'SF Pro Text', 'Inter', -apple-system, 'Helvetica Neue', 'Arial', sans-serif"
)
MONO_STACK      = "'SF Mono', 'JetBrains Mono', 'Menlo', 'Consolas', monospace"


# ---------------------------------------------------------------------------
# macOS: app-level policy + per-window capture/full-screen behavior
# ---------------------------------------------------------------------------

_ACCESSORY_APPLIED = False


def _macos_set_accessory_app() -> None:
    """
    Make the process an 'accessory' (agent) app via NSApplicationActivationPolicy.

    This is the piece that actually lets the overlay appear over ANOTHER app's
    native full-screen Space. A regular app (a plain `python` process) can never
    float a window over another app's full-screen window regardless of window
    level or collectionBehavior — only accessory/agent apps can. Side effect:
    removes the Dock icon, which is fine (better, even) for a stealth overlay.

    Disable with OVERLAY_ACCESSORY_APP=0 if it interferes with anything.
    """
    global _ACCESSORY_APPLIED
    if _ACCESSORY_APPLIED or sys.platform != "darwin":
        return
    if os.getenv("OVERLAY_ACCESSORY_APP", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    try:
        from AppKit import NSApplication, NSApplicationActivationPolicyAccessory
        NSApplication.sharedApplication().setActivationPolicy_(
            NSApplicationActivationPolicyAccessory
        )
        _ACCESSORY_APPLIED = True
        print("[UI] macOS: app policy = accessory (can float over full-screen apps) ✓")
    except Exception as exc:
        print(f"[UI] macOS accessory policy failed: {exc}")


def _macos_configure_window(win_id: int, hide_from_capture: bool,
                            verbose: bool = True) -> None:
    """
    Configure the overlay's NSWindow so it:
      - floats above everything, INCLUDING other apps' native full-screen Spaces
        (a full-screen browser lives in its own Space — a normal floating window
        does NOT appear there without the FullScreenAuxiliary behavior).
      - sits at status-window level, above the Dock and meeting chrome.
      - (stealth mode only) is excluded from Zoom/Meet/QuickTime screen capture.

    MUST be re-applied on every show: Qt resets the NSWindow level and
    collectionBehavior each time show()/raise_() runs, which silently drops the
    full-screen-float behavior. Applied in BOTH stealth and demo modes — the
    only difference is whether we also hide it from screen capture.
    """
    if sys.platform != "darwin":
        return
    try:
        libobjc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        libobjc.sel_registerName.restype = ctypes.c_void_p
        libobjc.objc_msgSend.restype     = ctypes.c_void_p
        libobjc.objc_msgSend.argtypes    = [ctypes.c_void_p, ctypes.c_void_p]

        view   = ctypes.c_void_p(win_id)
        ns_win = libobjc.objc_msgSend(
            view, libobjc.sel_registerName(b"window")
        )
        if not ns_win:
            print("[UI] macOS: NSWindow not found — skipping")
            return

        _ulong = ctypes.cast(
            libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong),
        )
        _long = ctypes.cast(
            libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong),
        )

        # Collection behavior — THIS is what makes it appear over full-screen apps:
        #   NSWindowCollectionBehaviorCanJoinAllSpaces    (1<<0) — present on every Space
        #   NSWindowCollectionBehaviorStationary          (1<<4) — ignore Exposé/Spaces sweeps
        #   NSWindowCollectionBehaviorFullScreenAuxiliary (1<<8) — float OVER a
        #     full-screen window (e.g. a browser in native full-screen).
        _CAN_JOIN_ALL_SPACES  = 1 << 0
        _STATIONARY           = 1 << 4
        _FULLSCREEN_AUXILIARY = 1 << 8
        behavior = _CAN_JOIN_ALL_SPACES | _STATIONARY | _FULLSCREEN_AUXILIARY
        _ulong(ns_win, libobjc.sel_registerName(b"setCollectionBehavior:"), behavior)

        # Window level: sit above full-screen content. NSStatusWindowLevel (25)
        # can lose to some full-screen video layers, so use a higher level
        # (NSScreenSaverWindowLevel = 1000) to reliably float over full-screen.
        _OVERLAY_LEVEL = int(os.getenv("OVERLAY_WINDOW_LEVEL", "1000"))
        _long(ns_win, libobjc.sel_registerName(b"setLevel:"), _OVERLAY_LEVEL)

        # Keep the overlay visible when OUR app deactivates. Qt.Tool maps to an
        # NSPanel, which defaults to hidesOnDeactivate=YES — so clicking a text
        # field in the browser (focus leaves us) would make the overlay vanish.
        # Setting it NO lets the user type into the page while the overlay stays.
        _ulong(ns_win, libobjc.sel_registerName(b"setHidesOnDeactivate:"), 0)

        # Make the panel NON-ACTIVATING: showing/raising it must NEVER become the
        # key window or steal keyboard focus, so typing into the browser text
        # field is never interrupted (e.g. by an answer or the double-Cmd recall).
        # NSWindowStyleMaskNonactivatingPanel = 1 << 7.
        try:
            _uint_get = ctypes.cast(
                libobjc.objc_msgSend,
                ctypes.CFUNCTYPE(ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_void_p),
            )
            cur_mask = int(_uint_get(ns_win, libobjc.sel_registerName(b"styleMask")))
            _ulong(ns_win, libobjc.sel_registerName(b"setStyleMask:"), cur_mask | (1 << 7))
        except Exception:
            pass

        if hide_from_capture:
            # NSWindowSharingNone = 0 → excluded from Zoom/Meet screen capture.
            _ulong(ns_win, libobjc.sel_registerName(b"setSharingType:"), 0)

        # Force to front immediately (works even when Dash isn't the active app).
        libobjc.objc_msgSend(ns_win, libobjc.sel_registerName(b"orderFrontRegardless"))

        if verbose:
            mode = "stealth (capture-hidden)" if hide_from_capture else "demo (capture-visible)"
            print(f"[UI] macOS: overlay floats over full-screen apps · {mode} ✓")
    except Exception as exc:
        if verbose:
            print(f"[UI] macOS window configuration failed: {exc}")


# ---------------------------------------------------------------------------
# Overlay widget
# ---------------------------------------------------------------------------

class HintOverlay(QWidget):
    """Thread-safe hint overlay. Emit hint_signal(str) from any thread."""

    hint_signal   = pyqtSignal(str)   # final live answer → STACK a new card
    stream_signal = pyqtSignal(str)   # partial text during streaming → newest card
    replace_signal = pyqtSignal(str)  # history nav / status → REPLACE with one card
    pin_signal    = pyqtSignal(bool)  # toggle no-auto-dismiss (pinned) mode
    hide_signal   = pyqtSignal()      # unpin + hide the overlay immediately
    question_signal = pyqtSignal(str, str)       # (question, source) → shown above the next answer
    status_signal   = pyqtSignal(str)            # ready | listening | transcribing | thinking | error
    model_signal    = pyqtSignal(str)            # active model name for the header chip
    history_signal  = pyqtSignal(str, str, str)  # (position, question, answer) → replace view

    def __init__(self) -> None:
        super().__init__()
        self._macos_applied = False
        self._hide_from_capture = not OVERLAY_DEMO_MODE
        self._streaming = False
        self._pinned = False
        self._dragging = False        # left-button drag in progress
        self._user_moved = False      # user dragged → don't auto-snap to corner
        self._drag_offset = None
        self._pending_question = None   # (question, source) for the next card
        mode = "DEMO (capture-visible)" if not self._hide_from_capture else "STEALTH (capture-hidden)"
        print(f"[UI] Overlay mode: {mode}")
        # Become an accessory app so the overlay can float over other apps'
        # full-screen Spaces (QApplication already exists by the time we're here).
        _macos_set_accessory_app()
        self._setup_window()
        self._setup_ui()
        # Single inactivity timer hides the WHOLE overlay (cards persist so you
        # can scroll back through them until then).
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)
        self.hint_signal.connect(self.show_hint)
        self.stream_signal.connect(self._on_stream_chunk)
        self.replace_signal.connect(self.show_single)
        self.pin_signal.connect(self.set_pinned)
        self.hide_signal.connect(self.hide_and_unpin)
        # Live feedback: animated "thinking" row on a pending card, and a
        # pulsing status dot while listening or answering.
        self._pending_lbl = None
        self._pending_t0 = 0.0
        self._pending_tick = 0
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(120)
        self._anim_timer.timeout.connect(self._animate)
        self.question_signal.connect(self.set_question)
        self.status_signal.connect(self.set_status)
        self.model_signal.connect(self.set_model)
        self.history_signal.connect(self.show_history)

    # ------------------------------------------------------------------
    # Window flags
    # ------------------------------------------------------------------

    def _setup_window(self) -> None:
        self.setWindowFlags(
            Qt.FramelessWindowHint       |
            Qt.WindowStaysOnTopHint      |
            Qt.Tool                      |
            Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFixedWidth(WINDOW_WIDTH)
        self._reposition()

    def _screen_geo(self):
        screens = QApplication.screens()
        # OVERLAY_SCREEN env var: integer index to pin to a specific screen.
        # Leave unset (or "auto") to follow the cursor.
        screen_idx = os.getenv("OVERLAY_SCREEN", "auto").strip()
        if screen_idx.isdigit() and int(screen_idx) < len(screens):
            screen_obj = screens[int(screen_idx)]
        else:
            from PyQt5.QtGui import QCursor
            screen_obj = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        return screen_obj.availableGeometry()

    def _resize_to_content(self) -> None:
        """
        Size the conversation scroll area to fit the stacked cards, capped so the
        window never exceeds the screen. Overflow scrolls (scroll UP for older
        answers) rather than growing off-screen.
        """
        if not self._cards:
            return
        screen = self._screen_geo()
        # Body budget: reserve room for header + divider + footer + margins.
        max_body = max(140, screen.height() - 2 * EDGE_INSET - 150)
        self._cards_layout.activate()
        width = self._conv_scroll.viewport().width() or (WINDOW_WIDTH - 32)
        lay = self._cards_layout
        needed = lay.heightForWidth(width) if lay.hasHeightForWidth() else -1
        if needed <= 0:
            needed = self._cards_container.sizeHint().height()
        self._conv_scroll.setFixedHeight(max(60, min(needed + 2, max_body)))
        self.adjustSize()
        self._reposition()
        if not getattr(self, "_in_second_pass", False):
            # Wrapped labels only know their final height after one layout
            # pass, so measure once more shortly after the LAST change and pin
            # the view to the newest card. Restarting the timer coalesces bursts.
            if not hasattr(self, "_relayout_timer"):
                self._relayout_timer = QTimer(self)
                self._relayout_timer.setSingleShot(True)
                self._relayout_timer.timeout.connect(self._resize_second_pass)
            self._relayout_timer.start(30)

    def _resize_second_pass(self) -> None:
        self._in_second_pass = True
        try:
            self._resize_to_content()
        finally:
            self._in_second_pass = False
        self._scroll_to_newest()

    def _reposition(self) -> None:
        screen = self._screen_geo()
        w, h = self.width(), self.height()

        if getattr(self, "_user_moved", False):
            # The user dragged it — keep their position, only clamp on-screen.
            x, y = self.x(), self.y()
        else:
            # Default: top-right corner.
            x = screen.right() - WINDOW_WIDTH - EDGE_INSET
            y = screen.top() + EDGE_INSET

        max_h = int(screen.height() * 0.70)
        if h > max_h:
            self.setMaximumHeight(screen.height() - 2 * EDGE_INSET)

        # Keep the whole panel on-screen.
        x = max(screen.left() + 4, min(x, screen.right() - w - 4))
        bottom_limit = screen.bottom() - EDGE_INSET
        if y + h > bottom_limit:
            y = max(screen.top() + EDGE_INSET, bottom_limit - h)
        y = max(screen.top() + 4, y)
        self.move(x, y)

    # ------------------------------------------------------------------
    # Dragging (frameless window — drag anywhere on the panel chrome)
    # ------------------------------------------------------------------

    def mousePressEvent(self, e) -> None:
        from PyQt5.QtCore import Qt as _Qt
        if e.button() == _Qt.LeftButton:
            self._dragging = True
            self._drag_offset = e.globalPos() - self.frameGeometry().topLeft()
            e.accept()

    def mouseMoveEvent(self, e) -> None:
        from PyQt5.QtCore import Qt as _Qt
        if getattr(self, "_dragging", False) and (e.buttons() & _Qt.LeftButton):
            self.move(e.globalPos() - self._drag_offset)
            self._user_moved = True     # stop auto-snapping to the corner
            e.accept()

    def mouseReleaseEvent(self, e) -> None:
        self._dragging = False
        e.accept()

    def reset_position(self) -> None:
        """Forget a manual drag and snap back to the default corner."""
        self._user_moved = False
        self._reposition()

    # ------------------------------------------------------------------
    # UI layout
    # ------------------------------------------------------------------

    @staticmethod
    def _chip_css(color: str = TEXT_MUTED, bg: str = BADGE_BG, border: str = CARD_BORDER) -> str:
        return (f"color: {color}; font-family: {FONT_STACK}; font-size: 10px; font-weight: 600; "
                f"letter-spacing: 0.02em; background: {bg}; padding: 3px 9px; "
                f"border-radius: 10px; border: 1px solid {border};")

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(0)

        # Header: wordmark · status · model · pin · history position
        header = QHBoxLayout()
        header.setSpacing(6)
        self._title = QLabel(
            f'<span style="color:{ACCENT_HEX};">◆</span>&nbsp;'
            f'<span style="color:{STRONG_HEX}; font-weight:700;">Dash</span>')
        self._title.setTextFormat(Qt.RichText)
        self._title.setStyleSheet(f"font-family: {FONT_STACK}; font-size: 13px; "
                                  "letter-spacing: -0.01em; background: transparent;")
        header.addWidget(self._title)
        header.addStretch(1)

        self._pos_chip = QLabel("")
        self._pos_chip.setStyleSheet(self._chip_css(ACCENT_HEX, INLINE_CODE_BG, "rgba(139,157,255,0.25)"))
        self._pos_chip.hide()
        header.addWidget(self._pos_chip)

        self._pin_chip = QLabel("Pinned")
        self._pin_chip.setStyleSheet(self._chip_css(STRONG_HEX))
        self._pin_chip.hide()
        header.addWidget(self._pin_chip)

        self._model_chip = QLabel(self._short_model(os.getenv("LLM_MODEL", "openai/gpt-oss-120b")))
        self._model_chip.setStyleSheet(self._chip_css(TEXT_DIM))
        header.addWidget(self._model_chip)

        self._live_badge = QLabel()
        self._live_badge.setTextFormat(Qt.RichText)
        header.addWidget(self._live_badge)
        self.set_status("ready")
        root.addLayout(header)

        root.addSpacing(12)

        # Conversation view — answers stack newest-at-bottom inside a scroll
        # area, so a back-to-back question doesn't wipe what you're reading and
        # you can scroll UP to revisit previous responses.
        self._cards_container = QWidget()
        self._cards_container.setAttribute(Qt.WA_TranslucentBackground, True)
        self._cards_layout = QVBoxLayout(self._cards_container)
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        self._cards_layout.setSpacing(10)

        self._conv_scroll = QScrollArea()
        self._conv_scroll.setWidgetResizable(True)
        self._conv_scroll.setFrameShape(QFrame.NoFrame)
        self._conv_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._conv_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._conv_scroll.setAttribute(Qt.WA_TranslucentBackground, True)
        self._conv_scroll.viewport().setAttribute(Qt.WA_TranslucentBackground, True)
        self._conv_scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget "
            "{ background: transparent; border: none; }"
            "QScrollBar:vertical { width: 6px; background: transparent; margin: 2px; }"
            "QScrollBar::handle:vertical { background: rgba(255,255,255,0.18); "
            "border-radius: 3px; min-height: 28px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }"
        )
        self._conv_scroll.setWidget(self._cards_container)
        root.addWidget(self._conv_scroll)
        self._cards: list = []          # oldest → newest
        self._streaming_card = None     # card currently receiving stream tokens

        root.addSpacing(10)
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background-color: {DIVIDER}; border: none;")
        root.addWidget(line)
        root.addSpacing(8)

        # Footer = the four shortcuts you actually use, as keycaps.
        self._footer = QLabel(self._shortcuts_line())
        self._footer.setTextFormat(Qt.RichText)
        self._footer.setWordWrap(True)
        self._footer.setStyleSheet(f"color: {TEXT_DIM}; font-family: {FONT_STACK}; "
                                   "font-size: 10px; background: transparent;")
        root.addWidget(self._footer)

        self.setLayout(root)

    @staticmethod
    def _short_model(name: str) -> str:
        n = (name or "").split("/")[-1]
        return n.replace("-instruct", "").replace("-versatile", "")

    def set_status(self, state: str) -> None:
        self._status = state
        self._render_status()
        if not hasattr(self, "_anim_timer"):
            return
        if state in ("listening", "thinking", "transcribing"):
            self._anim_timer.start()
        elif self._pending_lbl is None:
            self._anim_timer.stop()
        if state == "error" and self._pending_lbl is not None:
            try:
                self._pending_lbl.setText(
                    '<span style="color:#f87171;">●</span>&nbsp;&nbsp;'
                    f'<span style="color:{TEXT_MUTED};">Something went wrong. Check the Terminal window.</span>')
            except RuntimeError:
                pass
            self._pending_lbl = None
            self._streaming_card = None
            self._resize_to_content()
            self._reset_hide_timer()

    def _render_status(self, pulse: bool = False) -> None:
        label, dot = STATUS_STYLE.get(getattr(self, "_status", "ready"), STATUS_STYLE["ready"])
        live = getattr(self, "_status", "ready") in ("listening", "thinking", "transcribing")
        if pulse and live and (getattr(self, "_pending_tick", 0) // 4) % 2:
            dot_html = f'<span style="color:{dot}; ">○</span>'
        else:
            dot_html = f'<span style="color:{dot};">●</span>'
        border = dot if live else CARD_BORDER
        self._live_badge.setText(f'{dot_html}&nbsp;<span style="color:{TEXT_PRIMARY};">{label}</span>')
        self._live_badge.setStyleSheet(self._chip_css(bg=BADGE_BG, border=border))

    def set_model(self, name: str) -> None:
        self._model_chip.setText(self._short_model(name))

    def set_question(self, question: str, source: str = "voice") -> None:
        """A question was received: show it RIGHT AWAY in a new card with a live
        'Sending… / Thinking…' row, so you can see it's being processed before
        the first word of the answer arrives."""
        import time as _t
        self._pending_question = ((question or "").strip(), (source or "voice").strip())
        card = self._new_card()
        lbl = QLabel()
        lbl.setTextFormat(Qt.RichText)
        lbl.setStyleSheet(f"font-family: {FONT_STACK}; font-size: 12px; background: transparent; border: none;")
        card["layout"].addWidget(lbl)
        self._streaming_card = card
        self._pending_lbl = lbl
        self._pending_t0 = _t.monotonic()
        self._pending_tick = 0
        self._animate()
        self._anim_timer.start()
        self._pos_chip.hide()
        self._ensure_visible()
        self._resize_to_content()
        self._scroll_to_newest()
        self._hide_timer.stop()

    def _animate(self) -> None:
        """Advance the pending-row spinner and the status-dot pulse."""
        import time as _t
        self._pending_tick += 1
        if self._pending_lbl is not None:
            frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
            spin = frames[self._pending_tick % len(frames)]
            elapsed = _t.monotonic() - self._pending_t0
            step = "Sending to model" if elapsed < 0.6 else "Thinking"
            try:
                self._pending_lbl.setText(
                    f'<span style="color:{ACCENT_HEX}; font-family:{MONO_STACK};">{spin}</span>'
                    f'&nbsp;&nbsp;<span style="color:{TEXT_MUTED};">{step}…</span>'
                    f'&nbsp;&nbsp;<span style="color:{TEXT_DIM}; font-family:{MONO_STACK};">{elapsed:.1f}s</span>')
            except RuntimeError:      # label already deleted
                self._pending_lbl = None
        self._render_status(pulse=True)

    def _stop_pending(self) -> None:
        self._pending_lbl = None
        if self._status not in ("listening", "thinking", "transcribing"):
            self._anim_timer.stop()
            self._render_status()

    def _shortcuts_line(self) -> str:
        """Four keycaps for the most-used actions, plus the full legend key."""
        def cap(k):
            return (f'<span style="color:{TEXT_PRIMARY}; background:{BADGE_BG}; '
                    f'font-family:{MONO_STACK};">&nbsp;{k}&nbsp;</span>')
        try:
            import capture.screen_query as sq
            pc = sq.pretty_chord
            items = [(pc(sq.HOTKEY_TEXT), "Ask selection"), (pc(sq.HOTKEY_SCREENSHOT), "Screen"),
                     (pc(sq.HOTKEY_BACK) + pc(sq.HOTKEY_FORWARD)[-1:], "History"),
                     (pc(sq.HOTKEY_HELP), "All keys")]
        except Exception:
            items = [("⌃S", "All keys")]
        return "&nbsp;&nbsp;&nbsp;".join(f"{cap(k)}&nbsp;{label}" for k, label in items)

    def _refresh_footer(self) -> None:
        self._footer.setText(self._shortcuts_line())
        self._pin_chip.setVisible(bool(getattr(self, "_pinned", False)))

    def _apply_capture_mode(self) -> None:
        # Re-apply on EVERY show: Qt resets the native window level and
        # collectionBehavior each time show()/raise_() runs, which would drop the
        # full-screen-float + capture-hidden behavior. Log only the first time.
        _macos_configure_window(
            int(self.winId()), self._hide_from_capture,
            verbose=not self._macos_applied,
        )
        self._macos_applied = True

    # ------------------------------------------------------------------
    # Answer cards (stacking)
    # ------------------------------------------------------------------

    def _new_card(self) -> dict:
        """Create a fresh answer card (a content column), add it, return it."""
        holder = QFrame()
        holder.setStyleSheet(
            f"QFrame {{ background: {CARD_BG}; border: 1px solid {CARD_BORDER}; "
            f"border-radius: {CARD_RADIUS}px; }}"
        )
        outer = QVBoxLayout(holder)
        outer.setContentsMargins(14, 12, 14, 13)
        outer.setSpacing(8)
        q = self._pending_question
        self._pending_question = None
        if q and q[0]:
            outer.addWidget(self._question_label(*q))
            rule = QFrame()
            rule.setFixedHeight(1)
            rule.setStyleSheet(f"background-color: {DIVIDER}; border: none;")
            outer.addWidget(rule)
        body = QWidget()
        body.setStyleSheet("background: transparent; border: none;")
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(9)
        outer.addWidget(body)
        self._cards_layout.addWidget(holder)

        card = {"holder": holder, "layout": col, "stream_lbl": None, "text": ""}
        self._cards.append(card)

        while len(self._cards) > OVERLAY_MAX_CARDS:
            self._drop_card(self._cards[0])
        return card

    def _drop_card(self, card: dict) -> None:
        if card in self._cards:
            self._cards.remove(card)
        if self._streaming_card is card:
            self._streaming_card = None
        card["holder"].setParent(None)
        card["holder"].deleteLater()

    def _clear_card_content(self, card: dict) -> None:
        lay = card["layout"]
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        card["stream_lbl"] = None

    def _question_label(self, question: str, source: str) -> QLabel:
        import html as _html
        tag = {"voice": "VOICE", "audio": "VOICE", "text": "SELECTION",
               "screen": "SCREEN", "history": "HISTORY"}.get(source.lower(), source.upper())
        lbl = QLabel(
            f'<span style="color:{ACCENT_HEX}; font-size:9px; font-weight:700; '
            f'letter-spacing:0.08em;">{tag}</span>&nbsp;&nbsp;'
            f'<span style="color:{TEXT_MUTED};">{_html.escape(question[:220])}</span>')
        lbl.setTextFormat(Qt.RichText)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"font-family: {FONT_STACK}; font-size: 11.5px; background: transparent; "
                          "border: none;")
        return lbl

    # -- segment rendering (prose + copyable code blocks) --------------------
    def _prose_label(self, html: str) -> QLabel:
        lbl = QLabel()
        lbl.setWordWrap(True)
        lbl.setTextFormat(Qt.RichText)
        lbl.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lbl.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-family: {FONT_STACK}; background: transparent; "
            "font-size: 13.5px; font-weight: 400; padding: 0; border: none;"
        )
        lbl.setText(html)
        return lbl

    def _code_block(self, code: str, lang: str = "") -> QFrame:
        frame = QFrame()
        frame.setStyleSheet(
            f"QFrame {{ background: {CODE_BG}; border: 1px solid {CODE_BORDER}; "
            "border-radius: 8px; }"
        )
        v = QVBoxLayout(frame)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # Header row with a Copy button (top-right, shadcn style).
        header = QWidget()
        header.setStyleSheet("background: transparent; border: none;")
        hb = QHBoxLayout(header)
        hb.setContentsMargins(10, 7, 8, 0)
        hb.setSpacing(0)
        tag = QLabel((lang or "code").lower())
        tag.setStyleSheet(
            f"color: {ACCENT_HEX}; font-family: {MONO_STACK}; font-size: 9.5px; "
            "letter-spacing: 0.06em; background: transparent; border: none;")
        hb.addWidget(tag)
        hb.addStretch(1)
        btn = QPushButton("⧉ Copy")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(
            f"QPushButton {{ color: {TEXT_MUTED}; background: transparent; "
            f"border: 1px solid {CARD_BORDER}; border-radius: 6px; padding: 2px 10px; "
            f"font-family: {FONT_STACK}; font-size: 10px; }}"
            "QPushButton:hover { color: #ffffff; border-color: #3a3a3d; "
            "background: rgba(255,255,255,0.06); }"
        )

        def _copy(_=False, c=code, b=btn):
            QApplication.clipboard().setText(c)
            b.setText("Copied ✓")
            QTimer.singleShot(1200, lambda: b.setText("⧉ Copy") if b else None)
        btn.clicked.connect(_copy)
        hb.addWidget(btn)
        v.addWidget(header)

        code_lbl = QLabel(code)
        code_lbl.setWordWrap(True)
        code_lbl.setTextFormat(Qt.PlainText)
        code_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        code_lbl.setStyleSheet(
            "color: #e6e8f0; background: transparent; border: none; "
            f"font-family: {MONO_STACK}; font-size: 11.5px; line-height: 150%; "
            "padding: 6px 11px 11px 11px;"
        )
        v.addWidget(code_lbl)
        return frame

    @staticmethod
    def _split_segments(text: str):
        """Split on ``` fences → [('prose', text) | ('code', (code, lang)), ...]."""
        import re
        out = []
        for i, seg in enumerate(re.split(r"```", text.strip())):
            if i % 2 == 1:
                code, lang = seg, ""
                if "\n" in code:
                    first, rest = code.split("\n", 1)
                    if first.strip() and re.fullmatch(r"[A-Za-z0-9+#._-]{1,15}", first.strip()):
                        code, lang = rest, first.strip()
                out.append(("code", (code.strip("\n"), lang)))
            elif seg.strip():
                out.append(("prose", seg))
        return out

    def _render_answer(self, card: dict, text: str) -> None:
        """Render a finished answer: prose labels + copyable code blocks."""
        self._clear_card_content(card)
        card["text"] = text
        segments = self._split_segments(text)
        if not segments:
            card["layout"].addWidget(self._prose_label(""))
            return
        for kind, payload in segments:
            if kind == "code":
                card["layout"].addWidget(self._code_block(*payload))
            else:
                card["layout"].addWidget(self._prose_label(self._prose_html(payload)))

    def _clear_cards(self) -> None:
        """Tear down all cards (used before a replace)."""
        for card in list(self._cards):
            card["holder"].setParent(None)
            card["holder"].deleteLater()
        self._cards.clear()
        self._streaming_card = None

    def _reset_hide_timer(self) -> None:
        """(Re)start the single inactivity timer that hides the whole overlay.
        Scales with the newest answer's length; disabled while pinned."""
        self._hide_timer.stop()
        if self._pinned:
            return
        ms = HINT_DISPLAY_MS
        if self._cards:
            ms = self._display_ms_for(self._cards[-1].get("text", ""))
        self._hide_timer.start(ms)

    def _scroll_to_newest(self) -> None:
        sb = self._conv_scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    def set_pinned(self, pinned: bool) -> None:
        """Toggle no-auto-dismiss mode. Pinned → the overlay never auto-hides."""
        self._pinned = bool(pinned)
        if self._pinned:
            self._hide_timer.stop()
        else:
            self._reset_hide_timer()
        self._refresh_footer()
        print(f"[UI] Overlay {'PINNED — no auto-dismiss' if self._pinned else 'unpinned'}")

    def hide_and_unpin(self) -> None:
        """Cmd+Shift+H: unpin and hide the overlay right away."""
        self._pinned = False
        self._hide_timer.stop()
        self.hide()
        self._refresh_footer()
        print("[UI] Overlay hidden (Cmd+Shift+H)")

    # ------------------------------------------------------------------
    # Custom painting
    # ------------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        w, h = self.width(), self.height()
        # Inset by 0.5px so the 1px border isn't clipped by the widget edge.
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, BORDER_RADIUS, BORDER_RADIUS)

        # Clean near-black surface.
        painter.setPen(Qt.NoPen)
        painter.setBrush(BG_COLOR)
        painter.drawPath(path)

        # Single subtle hairline border (shadcn card look).
        pen = QPen(BORDER_COLOR)
        pen.setWidthF(1.0)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def _prose_html(chunk: str) -> str:
        """Markdown-lite → Qt rich text: paragraphs, bullet and numbered lists,
        **bold**, `inline code` chips and LABEL: headers in the accent colour."""
        import html as _html
        import re
        label_re = re.compile(r"^([A-Z][A-Z0-9 /()-]{1,24}:)(.*)$")
        bullet_re = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")

        def inline(t: str) -> str:
            t = _html.escape(t)
            t = re.sub(r"`([^`]+)`", rf'<span style="font-family:{MONO_STACK}; color:{STRONG_HEX}; '
                                     rf'background:{INLINE_CODE_BG};">&nbsp;\1&nbsp;</span>', t)
            t = re.sub(r"\*\*(.+?)\*\*", rf'<b style="color:{STRONG_HEX};">\1</b>', t)
            return t

        blocks, para, items = [], [], []

        def flush_para():
            if para:
                blocks.append(f'<p style="margin:0 0 6px 0;">{" ".join(para)}</p>')
                para.clear()

        def flush_list():
            if items:
                rows = "".join(
                    f'<tr><td style="color:{ACCENT_HEX}; padding:0 8px 3px 0; vertical-align:top;">•</td>'
                    f'<td style="padding:0 0 3px 0;">{it}</td></tr>' for it in items)
                blocks.append(f'<table cellspacing="0" cellpadding="0" style="margin:0 0 8px 0;">{rows}</table>')
                items.clear()

        for raw in chunk.splitlines():
            line = raw.strip()
            if not line:
                flush_para(); flush_list(); continue
            m_b = bullet_re.match(raw)
            m_l = label_re.match(line)
            if m_b:
                flush_para(); items.append(inline(m_b.group(1)))
            elif m_l:
                flush_para(); flush_list()
                blocks.append(
                    f'<p style="margin:2px 0 4px 0;"><span style="color:{ACCENT_HEX}; font-size:10px; '
                    f'font-weight:700; letter-spacing:0.06em;">{_html.escape(m_l.group(1).rstrip(":"))}</span></p>')
                rest = m_l.group(2).strip()
                if rest:
                    para.append(inline(rest))
            else:
                flush_list(); para.append(inline(line))
        flush_para(); flush_list()
        return "".join(blocks)

    # ------------------------------------------------------------------
    # Content-scaled auto-hide
    # ------------------------------------------------------------------

    @staticmethod
    def _display_ms_for(text: str) -> int:
        """
        Long coding answers need longer on screen. Base display time plus
        ~45ms per character beyond 300, capped at 60s.
        """
        extra = max(0, len(text) - 300)
        return min(HINT_DISPLAY_MS + extra * 45, 60_000)

    # ------------------------------------------------------------------
    # Streaming support
    # ------------------------------------------------------------------

    def _ensure_visible(self) -> None:
        self.setWindowOpacity(1.0)
        self.show()
        self.raise_()
        self._apply_capture_mode()

    def _on_stream_chunk(self, partial: str) -> None:
        """
        Streaming tokens for the CURRENT answer. Streams into a dedicated card;
        if a previous answer is still showing, this composes a NEW card below it
        rather than overwriting the one being read.
        """
        self._streaming = True
        if getattr(self, "_status", "") != "thinking":
            self.set_status("thinking")
        if self._streaming_card is None:
            self._streaming_card = self._new_card()
            self._ensure_visible()
        card = self._streaming_card
        if self._pending_lbl is not None:
            self._stop_pending()
        # Fast plain-text label during streaming (segments render on finalize).
        if card["stream_lbl"] is None:
            self._clear_card_content(card)
            lbl = self._prose_label("")
            lbl.setTextFormat(Qt.PlainText)
            card["layout"].addWidget(lbl)
            card["stream_lbl"] = lbl
        card["stream_lbl"].setText(partial.strip() + " ▍")
        self._resize_to_content()
        self._scroll_to_newest()

    # ------------------------------------------------------------------
    # Final display — STACK a card (live answers)
    # ------------------------------------------------------------------

    def show_hint(self, text: str) -> None:
        """
        Finalize a live answer as a card at the bottom of the conversation. If it
        was being streamed, finalize that card; otherwise stack a new one. The
        whole overlay auto-hides after an inactivity timer (unless pinned); cards
        persist so you can scroll UP to previous answers until then.
        """
        self._streaming = False
        if self._streaming_card is not None:
            card = self._streaming_card
            self._streaming_card = None
        else:
            card = self._new_card()

        self._pending_lbl = None
        self._render_answer(card, text)
        self._refresh_footer()
        self._pos_chip.hide()
        self.set_status("ready")

        self._resize_to_content()
        self._ensure_visible()
        self._scroll_to_newest()
        self._reset_hide_timer()
        print(f"[UI] Answer shown · {len(self._cards)} card(s)"
              + (" · PINNED" if self._pinned else ""))

    # ------------------------------------------------------------------
    # Replace display — single card (history nav / status messages)
    # ------------------------------------------------------------------

    def show_single(self, text: str) -> None:
        """
        Replace everything with ONE card. Used for history navigation
        (Cmd+Left/Right, double-Cmd) and status messages, where stacking a new
        card would be wrong.
        """
        self._streaming = False
        self._pending_lbl = None
        self._clear_cards()
        self._pos_chip.hide()
        self.set_status("ready")
        card = self._new_card()
        self._render_answer(card, text)
        self._refresh_footer()

        self._resize_to_content()
        self._ensure_visible()
        self._scroll_to_newest()
        self._reset_hide_timer()

    def show_history(self, position: str, question: str, answer: str) -> None:
        """History navigation: replace the view with one past Q&A and show its
        position (e.g. 3 / 12) as a chip in the header."""
        self._pending_question = (question, "history") if question else None
        self._pos_chip.setText(position)
        self._pos_chip.show()
        self.show_single(answer)
        self._pos_chip.show()
