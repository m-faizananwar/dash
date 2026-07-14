"""
audio/system_capture.py
Dash — ScreenCaptureKit System-Audio Capture (macOS 13+)

Why this exists:
    The loopback path (BlackHole / Microsoft Teams Audio + a Multi-Output Device)
    is fragile — recent macOS refuses to reliably route system output through
    virtual/aggregate devices, and the default-output switch keeps reverting.
    ScreenCaptureKit (SCK) captures ALL system audio directly at the OS level:
    no virtual devices, no Multi-Output Device, no output re-routing. It only
    needs the Screen Recording permission — which Dash already requires for the
    Cmd+Shift+I region-capture feature. This is the routing-free capture path.

How it plugs into the existing pipeline:
    The VAD loop in audio/capture.py consumes 16 kHz / mono / float32 numpy blocks
    from a queue. This backend produces exactly those blocks from SCK audio sample
    buffers (typically Float32 / 48 kHz / mono) and hands each one to `on_block`,
    so the downstream VAD → Whisper → classify → hint path is byte-for-byte
    identical to the microphone/loopback path.

PCM extraction:
    Each audio CMSampleBuffer → CMSampleBufferGetDataBuffer (a CMBlockBuffer) →
    CMBlockBufferCopyDataBytes copies the contiguous PCM into a Python bytearray →
    np.frombuffer as Float32. The AudioStreamBasicDescription (ASBD) tells us the
    sample rate, channel count and interleaving so we can fold to mono, then
    _resample_audio() (reused from audio.capture) downsamples 48 kHz → 16 kHz.
    CMBlockBufferCopyDataBytes is used deliberately instead of the raw
    CMBlockBufferGetDataPointer out-pointer, which pyobjc surfaces as an
    unusable integer tuple.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Callable, Optional

import numpy as np

_IS_MAC = sys.platform == "darwin"

# CoreAudio AudioStreamBasicDescription mFormatFlags bits we care about.
_kAudioFormatFlagIsFloat          = 0x1
_kAudioFormatFlagIsNonInterleaved = 0x20


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------

def capture_available() -> bool:
    """True on macOS with ScreenCaptureKit importable (macOS 13+ / pyobjc)."""
    if not _IS_MAC:
        return False
    try:
        import ScreenCaptureKit  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Dispatch queue (pyobjc has no libdispatch module — build one via ctypes and
# wrap the raw pointer as an ObjC OS_dispatch_queue object).
# ---------------------------------------------------------------------------

def _make_dispatch_queue(label: bytes):
    import ctypes
    import objc

    libc = ctypes.CDLL(None)
    libc.dispatch_queue_create.restype = ctypes.c_void_p
    libc.dispatch_queue_create.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    ptr = libc.dispatch_queue_create(label, None)
    return objc.objc_object(c_void_p=ptr)


# ---------------------------------------------------------------------------
# PCM extraction: audio CMSampleBuffer → 16 kHz mono float32
# ---------------------------------------------------------------------------

def _extract_mono_16k(sample_buffer) -> Optional[np.ndarray]:
    """
    Extract Float32 PCM from an SCK audio CMSampleBuffer, fold to mono and
    resample to 16 kHz. Returns None when the buffer carries no usable audio.
    """
    import CoreMedia as cm

    n = cm.CMSampleBufferGetNumSamples(sample_buffer)
    if not n:
        return None

    fmt = cm.CMSampleBufferGetFormatDescription(sample_buffer)
    if fmt is None:
        return None
    asbd = cm.CMAudioFormatDescriptionGetStreamBasicDescription(fmt)
    if asbd is None:
        return None

    # pyobjc may hand back the AudioStreamBasicDescription either as a struct
    # with named fields OR as a plain tuple in CoreAudio field order:
    #   (mSampleRate, mFormatID, mFormatFlags, mBytesPerPacket,
    #    mFramesPerPacket, mBytesPerFrame, mChannelsPerFrame, mBitsPerChannel, ...)
    # The live SCK stream returns the tuple form, so handle both.
    if hasattr(asbd, "mChannelsPerFrame"):
        sample_rate = float(asbd.mSampleRate)
        flags       = int(asbd.mFormatFlags)
        channels    = int(asbd.mChannelsPerFrame)
        bits        = int(asbd.mBitsPerChannel)
    else:
        sample_rate = float(asbd[0])
        flags       = int(asbd[2])
        channels    = int(asbd[6])
        bits        = int(asbd[7])

    channels        = channels or 1
    bits            = bits or 32
    src_sr          = int(round(sample_rate)) or 48000
    is_float        = bool(flags & _kAudioFormatFlagIsFloat)
    non_interleaved = bool(flags & _kAudioFormatFlagIsNonInterleaved)

    block = cm.CMSampleBufferGetDataBuffer(sample_buffer)
    if block is None:
        return None
    total = cm.CMBlockBufferGetDataLength(block)
    if not total:
        return None

    dest = bytearray(total)
    status, filled = cm.CMBlockBufferCopyDataBytes(block, 0, total, dest)
    if status != 0 or filled is None:
        return None

    # SCK audio is Float32; keep an int16 fallback for completeness.
    if is_float and bits == 32:
        samples = np.frombuffer(bytes(filled), dtype=np.float32).astype(np.float32)
    elif bits == 16:
        samples = np.frombuffer(bytes(filled), dtype=np.int16).astype(np.float32) / 32768.0
    else:
        samples = np.frombuffer(bytes(filled), dtype=np.float32).astype(np.float32)

    if samples.size == 0:
        return None

    # Fold multi-channel → mono.
    if channels > 1:
        if non_interleaved:
            # Planar: channels stored as concatenated blocks [c0...][c1...].
            per = samples.shape[0] // channels
            if per == 0:
                return None
            samples = samples[: per * channels].reshape(channels, per).mean(axis=0)
        else:
            # Interleaved: [c0 c1 c0 c1 ...].
            frames = samples.shape[0] // channels
            if frames == 0:
                return None
            samples = samples[: frames * channels].reshape(frames, channels).mean(axis=1)

    # Reuse the pipeline's linear resampler (48 kHz → 16 kHz).
    from audio.capture import SAMPLE_RATE, _resample_audio
    if src_sr != SAMPLE_RATE:
        samples = _resample_audio(samples, src_sr, SAMPLE_RATE)
    return samples.astype(np.float32)


# ---------------------------------------------------------------------------
# ObjC delegate classes (defined lazily / once — ObjC classes can't be
# re-registered, so memoize).
# ---------------------------------------------------------------------------
_CLASSES = None


def _make_classes():
    """Define (once) and return (SCKAudioOutput, SCKStreamDelegate) classes."""
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES

    import objc
    from Foundation import NSObject
    import ScreenCaptureKit as sck

    audio_type = int(sck.SCStreamOutputTypeAudio)

    class _SCKAudioOutput(NSObject):
        """SCStreamOutput — receives audio sample buffers on a background queue."""

        def initWithBlockCallback_(self, on_block):
            self = objc.super(_SCKAudioOutput, self).init()
            if self is None:
                return None
            self._on_block = on_block
            return self

        def _stream_didOutputSampleBuffer_ofType_(self, stream, sample_buffer, of_type):
            # Guard the WHOLE callback: a throwing sample handler must never kill
            # the stream.
            try:
                if int(of_type) != audio_type:
                    return  # ignore the (tiny/ignored) video buffers
                cb = getattr(self, "_on_block", None)
                if cb is None:
                    return
                block = _extract_mono_16k(sample_buffer)
                if block is not None and block.size:
                    cb(block)
            except Exception as e:  # noqa: BLE001
                print(f"[SCK] sample-buffer callback error: {e}")

        # Explicit selector signature: void, self, _cmd, id stream,
        # CMSampleBufferRef, NSInteger type. The NSInteger ('q') for the type
        # argument is why we can't rely on pyobjc's default '@' encoding.
        stream_didOutputSampleBuffer_ofType_ = objc.selector(
            _stream_didOutputSampleBuffer_ofType_,
            selector=b"stream:didOutputSampleBuffer:ofType:",
            signature=b"v@:@^{opaqueCMSampleBuffer=}q",
        )

    class _SCKStreamDelegate(NSObject):
        """Minimal SCStreamDelegate — logs if the stream stops on its own."""

        def stream_didStopWithError_(self, stream, error):
            try:
                print(f"[SCK] Stream stopped with error: {error}")
            except Exception:  # noqa: BLE001
                pass

    _CLASSES = (_SCKAudioOutput, _SCKStreamDelegate)
    return _CLASSES


# ---------------------------------------------------------------------------
# Public capture backend
# ---------------------------------------------------------------------------

_PERMISSION_HINT = (
    "[SCK] Screen Recording permission needed — grant it in System Settings → "
    "Privacy & Security → Screen Recording, then restart."
)


class SystemAudioCapture:
    """
    ScreenCaptureKit system-audio capture. Feeds 16 kHz / mono / float32 numpy
    blocks to a caller-supplied `on_block`, exactly like the sounddevice path.
    """

    def __init__(self) -> None:
        self._stream = None
        self._output = None
        self._delegate = None
        self._queue = None
        self._on_block: Optional[Callable[[np.ndarray], None]] = None
        self._started = False
        # Auto-restart plumbing: SCK streams die with -3805 on long runs /
        # display changes / sleep-wake. A watchdog restarts them so the whole
        # interview stays covered.
        self._stop_event: Optional[threading.Event] = None
        self._stopping = False
        self._last_block_ts = 0.0
        self._restart_lock = threading.Lock()

    # -- shareable content (async → sync with a run-loop pump + timeout) -----
    def _get_first_display(self, timeout: float = 5.0):
        import ScreenCaptureKit as sck
        import CoreFoundation as cf

        done = threading.Event()
        result: dict = {"content": None, "error": None}

        def _handler(content, error):
            result["content"] = content
            result["error"] = error
            done.set()

        sck.SCShareableContent.getShareableContentWithCompletionHandler_(_handler)

        # Pump the run loop while we wait — the completion handler may be
        # delivered via the current thread's run loop.
        deadline = time.monotonic() + timeout
        while not done.is_set() and time.monotonic() < deadline:
            cf.CFRunLoopRunInMode(cf.kCFRunLoopDefaultMode, 0.05, True)

        if not done.is_set():
            print("[SCK] Timed out querying shareable content.")
            print(_PERMISSION_HINT)
            return None

        if result["error"] is not None:
            print(f"[SCK] Shareable content error: {result['error']}")
            print(_PERMISSION_HINT)
            return None

        content = result["content"]
        displays = content.displays() if content is not None else None
        if not displays or len(displays) == 0:
            print("[SCK] No displays available for capture.")
            print(_PERMISSION_HINT)
            return None

        return displays[0]

    def start(self, on_block: Callable[[np.ndarray], None], stop_event: threading.Event) -> bool:
        """
        Start SCK audio capture. Returns True on success, False (with a clear
        printed reason) otherwise. Also launches a watchdog that transparently
        restarts the stream if it dies mid-interview (SCK error -3805 etc.).
        """
        if not capture_available():
            print("[SCK] ScreenCaptureKit unavailable (needs macOS 13+ with pyobjc).")
            return False

        self._stop_event = stop_event
        self._stopping = False

        # Wrap on_block so every delivered buffer refreshes the liveness clock.
        def _tracked(block):
            self._last_block_ts = time.monotonic()
            on_block(block)

        self._on_block = _tracked
        self._last_block_ts = time.monotonic()

        if not self._build_and_start():
            return False

        watchdog = threading.Thread(
            target=self._watchdog_loop, daemon=True, name="SCKWatchdog"
        )
        watchdog.start()
        return True

    def _build_and_start(self) -> bool:
        """Build the SCStream and start it. Reusable for restarts."""
        import ScreenCaptureKit as sck
        import CoreMedia as cm

        display = self._get_first_display(timeout=5.0)
        if display is None:
            return False  # reason already printed

        try:
            OutputCls, DelegateCls = _make_classes()

            content_filter = sck.SCContentFilter.alloc().initWithDisplay_excludingWindows_(
                display, []
            )

            config = sck.SCStreamConfiguration.alloc().init()
            config.setCapturesAudio_(True)
            config.setSampleRate_(48000)
            config.setChannelCount_(1)
            # CRITICAL: never re-ingest Dash's own overlay/chime audio.
            try:
                config.setExcludesCurrentProcessAudio_(True)
            except Exception as e:  # noqa: BLE001
                print(f"[SCK] excludesCurrentProcessAudio unsupported here: {e}")
            # SCK requires a video config even for audio-only capture — make it
            # as cheap as possible (2x2 @ ~1 fps) and ignore the video buffers.
            config.setWidth_(2)
            config.setHeight_(2)
            config.setMinimumFrameInterval_(cm.CMTimeMake(1, 1))  # ~1 fps

            self._delegate = DelegateCls.alloc().init()
            self._stream = sck.SCStream.alloc().initWithFilter_configuration_delegate_(
                content_filter, config, self._delegate
            )
            if self._stream is None:
                print("[SCK] Failed to create SCStream.")
                return False

            self._output = OutputCls.alloc().initWithBlockCallback_(self._on_block)
            self._queue = _make_dispatch_queue(b"clutch.sck.audio")

            ok, add_err = self._stream.addStreamOutput_type_sampleHandlerQueue_error_(
                self._output, sck.SCStreamOutputTypeAudio, self._queue, None
            )
            if not ok:
                print(f"[SCK] addStreamOutput failed: {add_err}")
                return False

            # Start (async) — wait for completion so we can surface errors.
            started = threading.Event()
            start_err: dict = {}

            def _start_handler(error):
                if error is not None:
                    start_err["error"] = error
                started.set()

            self._stream.startCaptureWithCompletionHandler_(_start_handler)
            if not started.wait(timeout=10.0):
                print("[SCK] startCapture timed out.")
                return False
            if start_err:
                print(f"[SCK] startCapture failed: {start_err['error']}")
                print(_PERMISSION_HINT)
                return False

            self._started = True
            return True

        except Exception as e:  # noqa: BLE001
            print(f"[SCK] Failed to start system-audio capture: {e}")
            print(_PERMISSION_HINT)
            return False

    # -- watchdog / auto-restart ---------------------------------------------
    def _watchdog_loop(self) -> None:
        """
        SCK delivers audio buffers continuously (even during silence), so a gap
        in delivery means the stream died. Restart it when that happens, until
        the app is stopping.
        """
        stall = float(os.getenv("SCK_STALL_SECONDS", "3"))
        while self._stop_event is not None and not self._stop_event.is_set() and not self._stopping:
            self._stop_event.wait(1.0)
            if self._stopping or (self._stop_event and self._stop_event.is_set()):
                break
            if not self._started:
                continue
            if time.monotonic() - self._last_block_ts > stall:
                print(f"[SCK] No audio for {stall:.0f}s — stream died, restarting capture ...")
                self._restart()

    def _restart(self) -> None:
        with self._restart_lock:
            if self._stopping or (self._stop_event and self._stop_event.is_set()):
                return
            self._teardown_stream()
            # Brief settle before rebuilding (window-server connection recovery).
            time.sleep(0.4)
            if self._stopping or (self._stop_event and self._stop_event.is_set()):
                return
            if self._build_and_start():
                self._last_block_ts = time.monotonic()
                print("[SCK] Capture restarted ✓")
            else:
                print("[SCK] Restart attempt failed — watchdog will retry.")

    def _teardown_stream(self) -> None:
        """Best-effort teardown of a (possibly already-dead) stream."""
        stream = self._stream
        self._started = False
        if stream is not None:
            try:
                stream.stopCaptureWithCompletionHandler_(lambda error: None)
            except Exception:  # noqa: BLE001
                pass
        self._stream = None
        self._output = None
        self._delegate = None
        self._queue = None

    def stop(self) -> None:
        """Stop the stream cleanly and prevent watchdog restarts."""
        self._stopping = True
        stream = self._stream
        if stream is None:
            self._started = False
            return
        try:
            done = threading.Event()

            def _stop_handler(error):
                if error is not None:
                    print(f"[SCK] stopCapture error: {error}")
                done.set()

            stream.stopCaptureWithCompletionHandler_(_stop_handler)
            done.wait(timeout=5.0)
        except Exception as e:  # noqa: BLE001
            print(f"[SCK] stop() error: {e}")
        finally:
            self._started = False
            self._stream = None
            self._output = None
            self._delegate = None
            self._queue = None
