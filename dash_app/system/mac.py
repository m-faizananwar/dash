"""What Dash needs from macOS 13 or later. `windows.py` offers the same functions."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional

KEY_STORE = "the Keychain of your Mac"
TRAY_PLACE = "in the menu bar"
MICROPHONE_FIX = "Open System Settings, Privacy & Security, Microphone and turn Dash on."

_LABEL = "io.github.m-faizananwar.dash"
_PAGES = {"screen": "Privacy_ScreenCapture", "accessibility": "Privacy_Accessibility",
          "microphone": "Privacy_Microphone"}


def prepare_app() -> None:
    """The app bundle already names Dash."""


def reduce_motion() -> bool:
    """The person asked the system for less animation."""
    from AppKit import NSWorkspace

    return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())


def clipboard_number() -> int:
    """Changes every time anything is copied."""
    from AppKit import NSPasteboard

    return int(NSPasteboard.generalPasteboard().changeCount())


def press_copy() -> None:
    """Press Command+C in the app in front. Needs the Accessibility permission."""
    import Quartz

    # The shortcut's own keys may still be held; they would turn Copy into something else.
    held = (Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskShift
            | Quartz.kCGEventFlagMaskAlternate | Quartz.kCGEventFlagMaskControl)
    limit = time.monotonic() + 0.6
    while (time.monotonic() < limit and
           Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState) & held):
        time.sleep(0.02)
    for down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(None, 8, down)  # 8 is the C key
        Quartz.CGEventSetFlags(event, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def default_sound(kind: str) -> str:
    """The id of the microphone in use, asked afresh. Computer sound follows by itself."""
    import AVFoundation

    if kind != "input":
        return ""
    device = AVFoundation.AVCaptureDevice.defaultDeviceWithMediaType_(AVFoundation.AVMediaTypeAudio)
    return str(device.uniqueID()) if device is not None else ""


def tint_title_bar(_window_id: int, _background: str, _text: str) -> None:
    """The title bar follows the system's light or dark look by itself."""


def permissions() -> Dict[str, bool]:
    """Which permissions Dash has. A microphone nobody was asked about counts as allowed,
    because macOS asks the first time it is used."""
    import AVFoundation
    import Quartz
    from ApplicationServices import AXIsProcessTrusted

    microphone = AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(
        AVFoundation.AVMediaTypeAudio)
    return {"screen": bool(Quartz.CGPreflightScreenCaptureAccess()),
            "accessibility": bool(AXIsProcessTrusted()),
            "microphone": microphone in (0, 3)}


def ask_permission(name: str) -> None:
    """Show the system's own question, which also puts Dash in the list, then the page."""
    if name == "screen":
        import Quartz
        Quartz.CGRequestScreenCaptureAccess()
    elif name == "accessibility":
        from ApplicationServices import (AXIsProcessTrustedWithOptions,
                                         kAXTrustedCheckOptionPrompt)
        AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
    subprocess.run(["open", f"x-apple.systempreferences:com.apple.preference.security?{_PAGES[name]}"],
                   check=False)


def prepare_overlay(view_id: int, in_capture: bool) -> bool:
    """Keep the overlay above full-screen apps and set whether screen sharing shows it."""
    from PySide6.QtGui import QGuiApplication

    if QGuiApplication.platformName() != "cocoa":  # `view_id` is only a Mac window there
        return False
    import objc
    from AppKit import (NSStatusWindowLevel, NSWindowCollectionBehaviorCanJoinAllSpaces,
                        NSWindowCollectionBehaviorFullScreenAuxiliary, NSWindowSharingNone,
                        NSWindowSharingReadOnly)

    window = objc.objc_object(c_void_p=view_id).window()
    window.setLevel_(NSStatusWindowLevel)
    window.setCollectionBehavior_(NSWindowCollectionBehaviorCanJoinAllSpaces
                                  | NSWindowCollectionBehaviorFullScreenAuxiliary)
    window.setHidesOnDeactivate_(False)
    window.setSharingType_(NSWindowSharingReadOnly if in_capture else NSWindowSharingNone)
    return True


# -- start at sign-in ----------------------------------------------------------------


def _agent() -> Path:
    return Path.home() / f"Library/LaunchAgents/{_LABEL}.plist"


def starts_at_sign_in() -> Optional[bool]:
    """None when Dash runs from its source code, which the system can't start."""
    return _agent().exists() if getattr(sys, "frozen", False) else None


def start_at_sign_in(wanted: bool) -> None:
    """A launch agent works for apps with and without a paid certificate."""
    place = _agent()
    if not wanted:
        place.unlink(missing_ok=True)
        return
    place.parent.mkdir(parents=True, exist_ok=True)
    part = place.with_suffix(".part")
    part.write_bytes(plistlib.dumps({
        "Label": _LABEL, "ProgramArguments": [sys.executable, "--hidden"], "RunAtLoad": True,
        "ProcessType": "Interactive", "LimitLoadToSessionType": "Aqua",
        "AssociatedBundleIdentifiers": _LABEL}))
    os.replace(part, place)
