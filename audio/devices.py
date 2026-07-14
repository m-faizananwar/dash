"""
audio/devices.py
List and resolve PortAudio input devices (microphone, BlackHole, WASAPI loopback, etc.)
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import sounddevice as sd


def iter_input_devices() -> Iterable[Tuple[int, dict]]:
    for i, desc in enumerate(sd.query_devices()):
        if desc["max_input_channels"] >= 1:
            yield i, desc


def format_device_lines() -> List[str]:
    lines: List[str] = []
    try:
        default_in, _ = sd.default.device
    except Exception:
        default_in = None
    lines.append("")
    lines.append("Input-capable devices (set CLUTCH_INPUT_DEVICE to a name substring or index):")
    lines.append("")
    for i, d in iter_input_devices():
        mark = "  ← default input" if default_in is not None and i == default_in else ""
        sr = float(d["default_samplerate"])
        lines.append(f"  [{i}] {d['name']}{mark}")
        lines.append(f"      default sample rate: {sr:.0f} Hz, max in ch: {d['max_input_channels']}")
    lines.append("")
    return lines


def print_input_devices() -> None:
    for line in format_device_lines():
        print(line)


def resolve_input_device(spec: Optional[str]) -> Optional[int]:
    """
    Map CLUTCH_INPUT_DEVICE env value to a PortAudio device index.

    None / empty / 'default' / 'mic' → None (use PortAudio default input).

    Digit string → that device index (must have input channels).

    Otherwise → case-insensitive substring match against input device names;
    must match exactly one device.
    """
    raw = (spec or "").strip()
    if not raw or raw.lower() in ("default", "none", "mic", "microphone"):
        return None

    devices = sd.query_devices()

    if raw.isdigit():
        idx = int(raw)
        if idx < 0 or idx >= len(devices):
            raise ValueError(
                f"CLUTCH_INPUT_DEVICE={raw!r}: index out of range (0–{len(devices) - 1}). "
                "Run: python audio/capture.py --list-devices"
            )
        if devices[idx]["max_input_channels"] < 1:
            raise ValueError(
                f"Device [{idx}] {devices[idx]['name']!r} has no input channels."
            )
        return idx

    needle = raw.lower()
    matches: List[int] = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] < 1:
            continue
        if needle in str(d["name"]).lower():
            matches.append(i)

    if not matches:
        raise ValueError(
            f"No input device name contains {raw!r}. "
            "Run: python audio/capture.py --list-devices"
        )
    if len(matches) > 1:
        lines = [f"  [{i}] {devices[i]['name']}" for i in matches]
        raise ValueError(
            f"CLUTCH_INPUT_DEVICE={raw!r} matches multiple devices:\n"
            + "\n".join(lines)
            + "\nUse a longer substring or a numeric index."
        )
    return matches[0]


def device_default_input(device: Optional[int]) -> int:
    """PortAudio index used to read default_samplerate (default mic if device is None)."""
    if device is not None:
        return device
    idx, _ = sd.default.device
    return idx
