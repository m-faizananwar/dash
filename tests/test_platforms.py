"""Windows and macOS offer the same things.

The macOS half runs against small stand-ins for Apple's frameworks, so mistakes in our own
code show up on any computer. A stand-in only knows the names it was given; the workflow
on GitHub runs the same tests, and the packaged app, on real Macs.
"""

import inspect
import plistlib
import sys
import threading
import time
import types

import numpy as np
import pytest

from dash_app.engine import sources
from dash_app.system import chords, mac, windows
from dash_app.system.mac_hotkeys import MacHotkeys

# What a person can do, and what does it on each system.
PARITY = {
    "hear the computer": ("WindowsSystemSound", "MacSystemSound"),
    "hear a microphone": ("Microphone", "Microphone"),
}


def functions(module):
    return {name: str(inspect.signature(item)) for name, item in vars(module).items()
            if inspect.isfunction(item) and item.__module__ == module.__name__
            and not name.startswith("_")}


def test_both_systems_offer_the_same_functions():
    assert {name: text.replace("_name", "name") for name, text in functions(windows).items()}.keys() \
        == functions(mac).keys()
    for name in functions(mac):
        ours, theirs = (inspect.signature(getattr(module, name)) for module in (windows, mac))
        assert len(ours.parameters) == len(theirs.parameters), name
        assert ours.return_annotation == theirs.return_annotation, name
    for fact in ("KEY_STORE", "TRAY_PLACE", "MICROPHONE_FIX"):
        assert getattr(windows, fact) and getattr(mac, fact) and \
            getattr(windows, fact) != getattr(mac, fact)


def test_both_systems_have_a_source_for_every_kind_of_sound():
    for names in PARITY.values():
        for name in names:
            kind = getattr(sources, name)
            assert kind.start is not sources.Source.start and kind.stop is not sources.Source.stop


# -- start at sign-in ----------------------------------------------------------------


def test_mac_starts_at_sign_in(tmp_path, monkeypatch):
    monkeypatch.setattr(mac.Path, "home", staticmethod(lambda: tmp_path))
    assert mac.starts_at_sign_in() is None  # not a packaged copy
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/Applications/Dash.app/Contents/MacOS/Dash")
    assert mac.starts_at_sign_in() is False
    mac.start_at_sign_in(True)
    assert mac.starts_at_sign_in() is True
    saved = plistlib.loads((tmp_path / "Library/LaunchAgents/io.github.m-faizananwar.dash.plist")
                           .read_bytes())
    assert saved["ProgramArguments"] == ["/Applications/Dash.app/Contents/MacOS/Dash", "--hidden"]
    assert saved["RunAtLoad"] is True and saved["Label"] == "io.github.m-faizananwar.dash"
    mac.start_at_sign_in(False)
    mac.start_at_sign_in(False)
    assert mac.starts_at_sign_in() is False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_windows_starts_at_sign_in(monkeypatch):
    import winreg

    base = rf"Software\DashTests\{time.time_ns()}"
    monkeypatch.setattr(windows, "_RUN", base + r"\Run")
    monkeypatch.setattr(windows, "_APPROVED", base + r"\Approved")
    assert windows.starts_at_sign_in() is None
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\Program Files\Dash\Dash.exe")
    try:
        assert windows.starts_at_sign_in() is False
        windows.start_at_sign_in(True)
        assert windows.starts_at_sign_in() is True
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, windows._RUN) as key:
            assert winreg.QueryValueEx(key, "Dash")[0] == r'"C:\Program Files\Dash\Dash.exe" --hidden'
        # Task Manager's switch counts too, and turning it on here clears it.
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, windows._APPROVED) as key:
            winreg.SetValueEx(key, "Dash", 0, winreg.REG_BINARY, bytes([3]) + bytes(11))
        assert windows.starts_at_sign_in() is False
        windows.start_at_sign_in(True)
        assert windows.starts_at_sign_in() is True
        windows.start_at_sign_in(False)
        windows.start_at_sign_in(False)
        assert windows.starts_at_sign_in() is False
    finally:
        for name in (windows._RUN, windows._APPROVED, base):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, name)
            except OSError:
                pass


# -- macOS with stand-ins --------------------------------------------------------------


def framework(monkeypatch, name, **parts):
    module = types.ModuleType(name)
    vars(module).update(parts)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def quartz(monkeypatch):
    """Enough of Quartz for shortcuts, copying and permissions."""
    state = types.SimpleNamespace(trusted=True, screen=True, held=0, posted=[], handler=None,
                                  asked=[], enabled=[])
    flags = dict(kCGEventFlagMaskCommand=1 << 20, kCGEventFlagMaskShift=1 << 17,
                 kCGEventFlagMaskAlternate=1 << 19, kCGEventFlagMaskControl=1 << 18)

    def tap(_where, _place, _option, _mask, handler, _info):
        if not state.trusted:
            return None
        state.handler = handler
        return "tap"

    framework(
        monkeypatch, "Quartz", **flags, kCGEventKeyDown=10, kCGEventFlagsChanged=12,
        kCGEventTapDisabledByTimeout=-2, kCGEventTapDisabledByUserInput=-1,
        kCGSessionEventTap=1, kCGHeadInsertEventTap=0, kCGEventTapOptionDefault=0,
        kCGKeyboardEventKeycode="code", kCGKeyboardEventAutorepeat="repeat",
        kCGEventSourceStateHIDSystemState=1, kCGHIDEventTap=0, kCFRunLoopDefaultMode="mode",
        CGEventMaskBit=lambda bit: 1 << bit, CGEventTapCreate=tap,
        CGEventTapEnable=lambda _tap, on: state.enabled.append(on),
        CFMachPortCreateRunLoopSource=lambda *_: "source", CFRunLoopGetCurrent=lambda: "loop",
        CFRunLoopAddSource=lambda *_: None, CFRunLoopRunInMode=lambda *_: time.sleep(0.01),
        CGEventGetIntegerValueField=lambda event, field: event[field],
        CGEventGetFlags=lambda event: event["flags"],
        CGEventSourceFlagsState=lambda _state: state.held,
        CGEventCreateKeyboardEvent=lambda _source, code, down: {"code": code, "down": down},
        CGEventSetFlags=lambda event, value: event.update(flags=value),
        CGEventPost=lambda _where, event: state.posted.append(event),
        CGPreflightScreenCaptureAccess=lambda: state.screen,
        CGRequestScreenCaptureAccess=lambda: state.asked.append("screen"))
    framework(monkeypatch, "ApplicationServices", AXIsProcessTrusted=lambda: state.trusted,
              kAXTrustedCheckOptionPrompt="prompt",
              AXIsProcessTrustedWithOptions=lambda options: state.asked.append(options))
    state.flags = flags
    return state


def until(test, seconds=4.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.01)
    return False


def test_mac_shortcuts_fire_once_and_other_keys_pass(quartz):
    pressed, tapped = [], []
    keys = MacHotkeys(pressed.append, lambda: tapped.append(1))
    try:
        assert keys.set({"text": chords.parse("Cmd+Shift+G")}, 0.45) == []
        command, shift = quartz.flags["kCGEventFlagMaskCommand"], quartz.flags["kCGEventFlagMaskShift"]

        def key(code, flags, repeat=0, kind=10):
            return quartz.handler(None, kind, {"code": code, "flags": flags, "repeat": repeat}, None)

        assert key(5, command | shift) is None and pressed == ["text"]
        assert key(5, command | shift, repeat=1) is None and pressed == ["text"]
        assert key(5, command) is not None and key(4, command | shift) is not None
        # Command twice, on its own, brings back the last answer.
        key(55, command, kind=12)
        assert not tapped
        key(55, command, kind=12)
        assert tapped == [1]
        # A key in between means the person was typing.
        key(55, command, kind=12)
        key(8, command)
        key(55, command, kind=12)
        assert tapped == [1]
        # macOS pauses slow taps; Dash turns itself back on.
        quartz.enabled.clear()
        quartz.handler(None, -2, {}, None)
        assert quartz.enabled == [True]
    finally:
        keys.stop()


def test_mac_shortcuts_start_once_the_permission_is_given(quartz):
    quartz.trusted = False
    keys = MacHotkeys(lambda _name: None, lambda: None)
    try:
        started = time.monotonic()
        assert keys.set({"text": chords.parse("Cmd+Shift+G")}, 0) == ["text"]
        assert time.monotonic() - started < 0.5  # the interface must not wait for this
        quartz.trusted = True
        assert keys.set({"text": chords.parse("Cmd+Shift+G")}, 0) == []
    finally:
        keys.stop()


def test_mac_copies_only_after_the_shortcut_is_let_go(quartz):
    quartz.held = quartz.flags["kCGEventFlagMaskShift"]
    threading.Timer(0.15, lambda: setattr(quartz, "held", 0)).start()
    started = time.monotonic()
    mac.press_copy()
    assert time.monotonic() - started >= 0.14
    command = quartz.flags["kCGEventFlagMaskCommand"]
    assert quartz.posted == [{"code": 8, "down": True, "flags": command},
                             {"code": 8, "down": False, "flags": command}]


@pytest.mark.parametrize("answer, allowed", [(0, True), (1, False), (2, False), (3, True)])
def test_mac_permissions(quartz, monkeypatch, answer, allowed):
    device = types.SimpleNamespace(authorizationStatusForMediaType_=lambda _kind: answer)
    framework(monkeypatch, "AVFoundation", AVCaptureDevice=device, AVMediaTypeAudio="soun")
    quartz.screen = False
    assert mac.permissions() == {"screen": False, "accessibility": True, "microphone": allowed}
    opened = []
    monkeypatch.setattr(mac.subprocess, "run", lambda command, **_: opened.append(command[1]))
    for name in ("screen", "accessibility", "microphone"):
        mac.ask_permission(name)
    assert quartz.asked == ["screen", {"prompt": True}]
    assert [address.split("?")[1] for address in opened] == [
        "Privacy_ScreenCapture", "Privacy_Accessibility", "Privacy_Microphone"]


def test_a_blocked_microphone_is_explained(monkeypatch):
    monkeypatch.setattr(sources.desktop, "permissions", lambda: {"microphone": False})
    with pytest.raises(sources.AudioError) as problem:
        sources.Microphone().start(lambda _block: None)
    assert problem.value.kind == "permission" and "Microphone" in problem.value.fix


def test_mac_overlay_stays_above_full_screen_apps(monkeypatch):
    calls = {}

    class Window:
        def __getattr__(self, name):
            return lambda value: calls.__setitem__(name, value)

    view = types.SimpleNamespace(window=lambda: Window())
    framework(monkeypatch, "objc", objc_object=lambda c_void_p: view)
    framework(monkeypatch, "AppKit", NSStatusWindowLevel=25, NSWindowSharingNone=0,
              NSWindowSharingReadOnly=1, NSWindowCollectionBehaviorCanJoinAllSpaces=1,
              NSWindowCollectionBehaviorFullScreenAuxiliary=256)
    monkeypatch.setattr("PySide6.QtGui.QGuiApplication.platformName", lambda: "offscreen")
    assert not mac.prepare_overlay(1234, True) and calls == {}  # not a Mac window: hands off
    monkeypatch.setattr("PySide6.QtGui.QGuiApplication.platformName", lambda: "cocoa")
    assert mac.prepare_overlay(1234, True)
    assert calls == {"setLevel_": 25, "setCollectionBehavior_": 257, "setHidesOnDeactivate_": False,
                     "setSharingType_": 1}


@pytest.mark.parametrize("planar", [False, True])
def test_mac_sound_becomes_mono(monkeypatch, planar):
    from dash_app.system import mac_sound

    left, right = np.array([0.2, 0.4], np.float32), np.array([0.4, 0.0], np.float32)
    data = np.concatenate([left, right]) if planar else np.stack([left, right], 1).ravel()
    raw = data.astype(np.float32).tobytes()

    def copy(_block, _start, size, into):
        into[:size] = raw
        return 0, into

    framework(monkeypatch, "CoreMedia", CMSampleBufferGetNumSamples=lambda _b: 2,
              CMSampleBufferGetFormatDescription=lambda _b: "format",
              CMAudioFormatDescriptionGetStreamBasicDescription=lambda _f: (
                  48000.0, 0, 0x21 if planar else 0x1, 8, 1, 8, 2, 32, 0),
              CMSampleBufferGetDataBuffer=lambda _b: "block",
              CMBlockBufferGetDataLength=lambda _b: len(raw), CMBlockBufferCopyDataBytes=copy)
    samples, rate = mac_sound._extract_mono("buffer")
    assert rate == 48000 and np.allclose(samples, [0.3, 0.2])


# -- names people see ------------------------------------------------------------------


def test_shortcuts_are_written_the_way_each_system_writes_them(monkeypatch):
    monkeypatch.setattr(chords.sys, "platform", "darwin")
    assert chords.pretty("Cmd+Shift+G") == "⇧⌘G" and chords.pretty("Ctrl+Cmd+Left") == "⌃⌘←"
    monkeypatch.setattr(chords.sys, "platform", "win32")
    assert chords.pretty("Ctrl+Alt+G") == "Ctrl+Alt+G"


def test_every_piece_of_the_puff_draws():
    from PySide6.QtCore import QSize
    from dash_app.ui import puff
    from dash_app.ui.icons import draw
    pieces = [puff.layer(name) for name in puff.SHAPES] + [puff.mark(side) for side in (16, 32, 40, 256)]
    for picture in pieces:
        image = draw(picture, QSize(64, 64))
        filled = sum(image.pixelColor(x, y).alpha() > 200 for x in range(64) for y in range(64))
        assert 100 < filled < 3900


def test_windows_keeps_the_answer_window_out_of_captures(monkeypatch):
    asked, allowed = [], {0, 0x1, 0x11}

    class Change:
        def __call__(self, _window, value):
            asked.append(value)
            return value in allowed

    monkeypatch.setattr(windows.ctypes, "WinDLL",
                        lambda _name: types.SimpleNamespace(SetWindowDisplayAffinity=Change()),
                        raising=False)
    assert windows.prepare_overlay(7, True) and asked == [0]
    assert windows.prepare_overlay(7, False) and asked == [0, 0x11]
    allowed.remove(0x11)  # an older Windows shows a black area instead
    assert windows.prepare_overlay(7, False) and asked[-2:] == [0x11, 0x1]
    allowed.clear()
    assert not windows.prepare_overlay(7, False)
