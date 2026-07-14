"""
audio/routing.py
Dash — Automatic Loopback Routing + Startup Self-Test (macOS)

Goal: "every voice from the other side is Dash's input" — reliably.

The loopback chain (interviewer app → system output → Multi-Output Device →
Microsoft Teams Audio / BlackHole → Dash) silently breaks whenever macOS
switches the default output (new headset plugged in, Bluetooth reconnect,
user changes Sound settings). Instead of trusting manual setup, the pipeline
calls ensure_loopback_routing() at startup to:

    1. Switch the system output to the Multi-Output Device
       (via SwitchAudioSource — `brew install switchaudio-osx`).
    2. Play a short soft chime through it while recording from the loopback
       input, proving the entire chain end-to-end.

If any step fails, it prints exactly what to fix — BEFORE the interview
starts, not after.

One thing that stays manual (one-time per headset, in Audio MIDI Setup):
the Multi-Output Device must have your current headset's checkbox ticked,
or you won't hear the interviewer yourself.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
load_dotenv(_ROOT / ".env")

_IS_MAC = sys.platform == "darwin"

# Name of the aggregate output device the user created in Audio MIDI Setup.
MULTI_OUTPUT_NAME = os.getenv("MULTI_OUTPUT_NAME", "Multi-Output Device")
# Loopback specs that identify a system-audio capture device.
_LOOPBACK_HINTS = ("teams", "blackhole", "loopback", "soundflower")


def _switch_cli() -> Optional[str]:
    return shutil.which("SwitchAudioSource")


def current_output_device() -> str:
    cli = _switch_cli()
    if not cli:
        return ""
    try:
        out = subprocess.run([cli, "-c", "-t", "output"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return ""


def _set_output_device(name: str) -> bool:
    cli = _switch_cli()
    if not cli:
        return False
    try:
        out = subprocess.run([cli, "-s", name, "-t", "output"],
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0
    except Exception:
        return False


def is_loopback_spec(spec: str) -> bool:
    """True when CLUTCH_INPUT_DEVICE points at a system-audio loopback."""
    s = (spec or "").strip().lower()
    return any(h in s for h in _LOOPBACK_HINTS)


def self_test(loopback_index: int, chime_seconds: float = 0.35) -> bool:
    """
    Prove the chain: play a soft chime through the CURRENT default output and
    check it arrives on the loopback input. Returns True when audio flows.
    """
    import sounddevice as sd

    fs = 48000
    t = np.linspace(0, chime_seconds, int(fs * chime_seconds), endpoint=False)
    # Gentle two-tone chime, low volume — doubles as a "Dash ready" cue.
    tone = 0.12 * np.sin(2 * np.pi * 660 * t) * np.hanning(len(t))
    tone = tone.astype(np.float32).reshape(-1, 1)

    try:
        rec = sd.playrec(tone, samplerate=fs, channels=1,
                         device=(loopback_index, None))  # None = default output
        sd.wait()
    except Exception as e:
        print(f"[ROUTING] Self-test playback failed: {e}")
        return False

    rms = float(np.sqrt((rec[:, 0].astype(np.float64) ** 2).mean()))
    ok = rms > 0.004
    print(f"[ROUTING] Loopback self-test RMS: {rms:.4f} → {'PASS ✓' if ok else 'FAIL ✗'}")
    return ok


def ensure_loopback_routing(loopback_index: int) -> bool:
    """
    Make sure system output is the Multi-Output Device, then self-test the
    full chain. Returns True when Dash can hear system audio.
    """
    if not _IS_MAC:
        return True

    current = current_output_device()
    if not _switch_cli():
        print("[ROUTING] ⚠️  SwitchAudioSource not installed — cannot auto-route.")
        print("[ROUTING]    brew install switchaudio-osx")
    elif current == MULTI_OUTPUT_NAME:
        print(f"[ROUTING] System output already '{MULTI_OUTPUT_NAME}' ✓")
    else:
        _set_output_device(MULTI_OUTPUT_NAME)
        time.sleep(0.5)   # let CoreAudio settle
        after = current_output_device()
        if after == MULTI_OUTPUT_NAME:
            print(f"[ROUTING] Switched system output: '{current}' → '{MULTI_OUTPUT_NAME}' ✓")
        else:
            # Newer macOS versions revert programmatic default-output changes.
            print(f"[ROUTING] ⚠️  macOS reverted the output switch "
                  f"(still '{after}') — select it manually (steps below if the "
                  f"self-test fails).")

    ok = self_test(loopback_index)
    if not ok:
        print("=" * 65)
        print("[ROUTING] ❌ CLUTCH CANNOT HEAR SYSTEM AUDIO — fix before the interview:")
        print(f"  1. System Settings → Sound → Output → '{MULTI_OUTPUT_NAME}'")
        print(f"  2. Audio MIDI Setup → '{MULTI_OUTPUT_NAME}':")
        print("       ✅ your current headset   ✅ Microsoft Teams Audio (volume UP)")
        print("  3. Restart pipeline.py — you should hear a soft chime and see PASS.")
        print("=" * 65)
    else:
        print("[ROUTING] Dash can hear system audio ✓ "
              "(anything playing on this Mac reaches the interviewer pipeline)")
    return ok


if __name__ == "__main__":
    import sounddevice as sd
    from audio.devices import resolve_input_device

    spec = os.getenv("CLUTCH_INPUT_DEVICE", "")
    print(f"CLUTCH_INPUT_DEVICE={spec!r} | loopback: {is_loopback_spec(spec)}")
    print(f"Current output: {current_output_device()!r}")
    if is_loopback_spec(spec):
        idx = resolve_input_device(spec)
        ensure_loopback_routing(idx)
