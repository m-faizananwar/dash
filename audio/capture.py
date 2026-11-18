"""
audio/capture.py
Dash — Voice Activity Detection (VAD) Capture + Whisper Transcription

Architecture:
    - sounddevice.InputStream callback feeds ~32 ms audio blocks (at 16 kHz after
      optional resampling) into a queue
    - Main loop runs a VAD state machine: WAITING → SPEAKING → TRAILING
    - Records until silence is detected → sends the complete utterance to Whisper
    - No more fixed-interval chunking — every question is captured in full

Meeting / browser audio:
    Chrome does not expose “app-only” audio to Dash. Use a virtual loopback
    device (e.g. BlackHole on macOS) so Meet output is available as a microphone
    input, then set CLUTCH_INPUT_DEVICE in .env (see README).

VAD State Machine:
    WAITING  → RMS above SPEECH_THRESHOLD for consecutive frames → SPEAKING
    SPEAKING → accumulate audio; RMS below SILENCE_THRESHOLD for 1.2s → TRAILING
    TRAILING → confirm silence; finalize utterance → transcribe → WAITING
    SPEAKING → if audio exceeds 20s max → force-finalize → WAITING

Model: base.en (upgraded from tiny.en)
    - ~145MB vs 39MB for tiny.en
    - Significantly better word error rate, especially for CS terminology
    - CPU transcription: ~1.5-3s per 5-15s utterance (within latency budget)
"""

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Avoid importing torch / VAD when only listing devices.
if __name__ == "__main__":
    if "--list-devices" in sys.argv:
        from audio.devices import print_input_devices

        print_input_devices()
        raise SystemExit(0)
    print("Usage: python audio/capture.py --list-devices", file=sys.stderr)
    raise SystemExit(2)

import queue
import threading
import time
from collections import deque
from difflib import SequenceMatcher
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np
import sounddevice as sd

from audio.devices import device_default_input, print_input_devices, resolve_input_device
from audio.vad_model import GRUVADRunner
from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Audio constants
# ---------------------------------------------------------------------------
SAMPLE_RATE: int = 16000
BLOCK_SIZE:  int = 512          # ~32ms per callback block

# Timing (in blocks of BLOCK_SIZE samples)
_BLOCKS_PER_SEC = SAMPLE_RATE / BLOCK_SIZE

# VAD thresholds — overridden at runtime by _calibrate()
# These are conservative defaults; mic mode calibrates them, but in
# ScreenCaptureKit/loopback mode they're used as-is. Raise CLUTCH_SPEECH_THRESHOLD
# if quiet background audio (music, reels) keeps triggering false utterances.
SPEECH_THRESHOLD:  float = float(os.getenv("CLUTCH_SPEECH_THRESHOLD", "0.020"))
SILENCE_THRESHOLD: float = float(os.getenv("CLUTCH_SILENCE_THRESHOLD", "0.010"))

# Calibration params
_CALIB_SECONDS      = 1.5    # how long to measure ambient noise at startup
_SILENCE_MULTIPLIER = 1.8    # silence_threshold = noise_rms * this
_SPEECH_MULTIPLIER  = 5.0    # speech_threshold  = noise_rms * this
_MIN_SPEECH_T       = 0.015  # never go below this for speech threshold
_MIN_SILENCE_T      = 0.008  # never go below this for silence threshold

SILENCE_BLOCKS:    int = int(1.0 * _BLOCKS_PER_SEC)   # 1.0s silence → end utterance (more tolerant of short pauses)
MIN_SPEECH_BLOCKS: int = int(0.3 * _BLOCKS_PER_SEC)   # min 0.3s of speech
MAX_SPEECH_BLOCKS: int = int(16.0 * _BLOCKS_PER_SEC)  # force-finalize at 16s
PRE_BUFFER_BLOCKS: int = int(0.35 * _BLOCKS_PER_SEC)  # 0.35s pre-roll before speech

# Model
WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "base.en")

# Deduplication
DEDUP_SIMILARITY: float = 0.90
DEDUP_HISTORY:    int   = 1

# Min words for a valid transcript (after VAD, questions are usually complete)
MIN_TRANSCRIPT_WORDS: int = 3

# CLUTCH_INPUT_DEVICE values that select the ScreenCaptureKit system-audio
# backend instead of a PortAudio device (routing-free system capture, macOS 13+).
_SCK_SPECS = {"system", "systemaudio", "screencapturekit", "sck"}


def _is_sck_spec(spec: Optional[str]) -> bool:
    """True when CLUTCH_INPUT_DEVICE selects the ScreenCaptureKit backend."""
    return (spec or "").strip().lower() in _SCK_SPECS


# ---------------------------------------------------------------------------
# Resampling & device probing (loopback often 44.1 / 48 kHz; pipeline uses 16 kHz)
# ---------------------------------------------------------------------------

def _resample_audio(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Linear resample mono PCM to target_sr for Whisper / GRU VAD."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if orig_sr == target_sr or len(y) == 0:
        return y.astype(np.float32)
    duration = len(y) / float(orig_sr)
    n_new = max(1, int(round(duration * target_sr)))
    x_old = np.linspace(0.0, duration, num=len(y), endpoint=False)
    x_new = np.linspace(0.0, duration, num=n_new, endpoint=False)
    return np.interp(x_new, x_old, y).astype(np.float32)


def _input_channels_for_device(device: Optional[int]) -> int:
    """Use up to 2 channels (BlackHole 2ch is stereo); mono mics stay 1 ch."""
    idx = device_default_input(device)
    n = int(sd.query_devices(idx, "input")["max_input_channels"])
    return max(1, min(n, 2))


def _to_mono_float32(indata: np.ndarray) -> np.ndarray:
    """(frames,) or (frames, ch) → mono float32."""
    x = np.asarray(indata, dtype=np.float32)
    if x.ndim == 2:
        return x.mean(axis=1).astype(np.float32)
    return x.reshape(-1).astype(np.float32)


def _probe_input_stream(device: Optional[int]) -> Tuple[int, int, int]:
    """
    Choose (samplerate, blocksize, channels) that opens successfully.
    Tries 16 kHz first, then the device default rate.
    """
    idx_for_rate = device_default_input(device)
    info = sd.query_devices(idx_for_rate, "input")
    default_sr = int(round(float(info["default_samplerate"])))
    channels = _input_channels_for_device(device)

    candidates: List[int] = []
    for sr in (SAMPLE_RATE, default_sr):
        if sr not in candidates:
            candidates.append(sr)

    last_err: Optional[Exception] = None
    for sr in candidates:
        blocksize = max(1, int(round(BLOCK_SIZE * sr / SAMPLE_RATE)))
        try:
            with sd.InputStream(
                device=device,
                samplerate=sr,
                channels=channels,
                dtype="float32",
                blocksize=blocksize,
                latency="low",
            ):
                pass
            print(f"[AUDIO] Stream open OK at {sr} Hz, blocksize={blocksize}, ch={channels}")
            return sr, blocksize, channels
        except Exception as e:
            last_err = e

    raise RuntimeError(
        f"Could not open input (device={device!r}) at {candidates} Hz: {last_err}"
    ) from last_err


# ---------------------------------------------------------------------------
# CS interview initial prompt — primes Whisper with domain vocabulary
# ---------------------------------------------------------------------------
INITIAL_PROMPT = (
    "CS technical interview. Topics: data structures — stack and queue, "
    "binary search tree BST, linked list, min-heap and max-heap, hash table, "
    "graph, trie, deque, priority queue. "
    "Algorithms — binary search, merge sort, quicksort, dynamic programming, "
    "memoization, backtracking, invert a binary tree, inorder traversal, "
    "BFS breadth-first search, DFS depth-first search, Dijkstra's algorithm, "
    "time complexity Big O notation O of n log n. "
    "Networking — TCP versus UDP, three-way handshake SYN SYN-ACK ACK, "
    "HTTPS TLS encryption, REST API, DNS, load balancing, CDN. "
    "Operating systems — mutex lock, semaphore, deadlock, race condition, "
    "virtual memory, paging, context switching, process versus thread. "
    "Databases — SQL versus NoSQL, ACID, normalization, indexing, sharding, "
    "foreign key, primary key, JOIN inner left outer. "
    "OOP — polymorphism, encapsulation, inheritance, abstract class interface, "
    "design patterns singleton factory observer decorator. "
    "Web — React hooks, closures, async await, garbage collection, GIL. "
    "React and frontend — React, JSX, components, props and state, hooks, "
    "useState, useEffect, useContext, useRef, useMemo, useCallback, useReducer, "
    "custom hooks, the virtual DOM, reconciliation, keys, re-renders, React.memo, "
    "controlled versus uncontrolled components, lifting state up, Context API, "
    "Redux, Zustand, React Query, code splitting, lazy loading, Suspense, "
    "error boundaries, JavaScript, closures, hoisting, prototypes, this binding, "
    "the event loop, Promises, async await, the DOM, event delegation, bubbling, "
    "debounce and throttle, HTML5, CSS3, Flexbox, CSS Grid, the box model, media "
    "queries, responsive design, accessibility, ARIA, semantic HTML, TypeScript, "
    "Vite, Webpack, Babel, REST API, GraphQL, Jest, React Testing Library, Cypress. "
    "Node.js and JavaScript — Node.js, the event loop, libuv, non-blocking I/O, "
    "callbacks, Promises, async await, event emitters, streams, buffers, "
    "middleware, Express.js, Nest.js, npm and package.json, CommonJS require "
    "versus ES modules import, the require cache, closures, hoisting, prototypes, "
    "the prototypal chain, this binding, call apply bind, the call stack, "
    "microtasks and macrotasks, process.nextTick, setImmediate, the cluster module, "
    "worker threads, child processes, JWT authentication, middleware, CORS, "
    "REST and GraphQL, MongoDB and Mongoose, WebSockets, error-first callbacks. "
    "Backend, data and cloud — TypeScript, NestJS, dependency injection, DTOs, "
    "guards, interceptors, PostgreSQL, relational data modeling, normalization, "
    "indexing, B-tree and GIN indexes, EXPLAIN ANALYZE, query optimization, N plus one, "
    "transactions, ACID, isolation levels, MVCC, connection pooling, PgBouncer, "
    "read replicas, sharding, partitioning, Redis, caching, cache-aside, TTL, "
    "message queues, BullMQ, SQS, background workers, idempotency, dead-letter queue, "
    "microservices, serverless, AWS, EC2, ECS, Fargate, Lambda, S3, RDS, Aurora, "
    "ElastiCache, CloudFront, load balancer, VPC, IAM, CloudWatch, Docker, Kubernetes, "
    "CI CD, Terraform, infrastructure as code, observability, tracing, SLO, circuit breaker. "
    "MongoDB, document database, BSON, collections, embedding versus referencing, "
    "Mongoose, aggregation pipeline, match group lookup project, compound index, "
    "replica set, sharding, shard key, read preference, eventual consistency, CAP theorem, "
    "Express.js, routing, error-handling middleware, high availability, fault tolerance, "
    "horizontal scaling, load balancing, retries with backoff, graceful degradation, "
    "transactional outbox, saga pattern, performance tuning, profiling, bottleneck. "
    "Senior and team topics — code review, pull request, mentorship, technical decision, "
    "architecture decision record, design doc, Agile, Scrum, sprint planning, standup, "
    "retrospective, story points, product backlog, Kanban, WIP limit, definition of done. "
    "System design — microservices, message queue, cache eviction LRU, "
    "rate limiter, horizontal vertical scaling, distributed system, CAP theorem."
)

# ---------------------------------------------------------------------------
# Post-processing: known Whisper CS mishearings → correct terms
# ---------------------------------------------------------------------------
CS_CORRECTIONS = {
    "stack and a cube":       "stack and a queue",
    "stack and cube":         "stack and queue",
    " a cube":                " a queue",
    "mean heap":              "min-heap",
    "mean heap and max here": "min-heap and max-heap",
    "min heap and max here":  "min-heap and max-heap",
    "react books":            "React hooks",
    "invite a tree":          "invert a binary tree",
    "invite a binary tree":   "invert a binary tree",
    "invite the tree":        "invert the tree",
    "mute x":                 "mutex",
    "mute ex":                "mutex",
    "some more":              "semaphore",
    "import clocks":          "important locks",
    "big o":                  "Big O",
    "d fs":                   "DFS",
    "b fs":                   "BFS",
    "t c p":                  "TCP",
    "u d p":                  "UDP",
}

HALLUCINATIONS = [
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "[blank_audio]",
    "(upbeat music)",
    "[music]",
]

FILLER_TOKENS = {
    "", "um", "uh", "hmm", "hm", "ah", "er", "erm", "mm", "mmm",
    "um hm", "uh huh", "mhm", "huh", "oh",
    "okay", "ok", "right", "sure", "alright", "yeah", "yep",
    "you", "i", "me", "my",
}

QUESTION_STARTERS = {
    "what", "why", "how", "when", "where", "which", "who", "whom", "whose",
    "can", "could", "would", "should", "do", "does", "did", "is", "are", "was",
    "were", "tell", "explain", "describe", "compare", "difference",
}

# ---------------------------------------------------------------------------
# VAD state machine states
# ---------------------------------------------------------------------------
WAITING  = "waiting"
SPEAKING = "speaking"


# ---------------------------------------------------------------------------
# Whisper singleton
# ---------------------------------------------------------------------------
_whisper_model = None
_model_lock    = threading.Lock()


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        with _model_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                print(f"[AUDIO] Loading Whisper model: {WHISPER_MODEL} (CPU, int8) ...")
                _whisper_model = WhisperModel(
                    WHISPER_MODEL,
                    device="cpu",
                    compute_type="int8",
                )
                print(f"[AUDIO] Whisper {WHISPER_MODEL} loaded ✓")
    return _whisper_model


# ---------------------------------------------------------------------------
# Audio utilities
# ---------------------------------------------------------------------------

def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def _normalize(audio: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    """Normalise to target RMS. Always returns float32."""
    rms = _rms(audio)
    if rms < 1e-6:
        return audio.astype(np.float32)
    gain = float(np.clip(target_rms / rms, 0.1, 10.0))
    return np.clip(audio.astype(np.float64) * gain, -1.0, 1.0).astype(np.float32)


def _apply_cs_corrections(text: str) -> str:
    lower = text.lower()
    for wrong, correct in CS_CORRECTIONS.items():
        if wrong in lower:
            idx = lower.find(wrong)
            text = text[:idx] + correct + text[idx + len(wrong):]
            lower = text.lower()
    return text


def _clean_transcript(text: str) -> str:
    text = text.strip()
    lower = text.lower()
    for artifact in HALLUCINATIONS:
        if lower.startswith(artifact):
            return ""
    return " ".join(text.split())


def _is_excessively_repetitive(text: str) -> bool:
    """Filter obvious ASR loops, e.g. the same clause repeated many times."""
    raw = text.strip().lower()
    if not raw:
        return False
    tokens = raw.replace("…", " ").split()
    if len(tokens) >= 12:
        unique_ratio = len(set(tokens)) / max(len(tokens), 1)
        if unique_ratio < 0.38:
            return True

    normalized = raw.replace("?", ".").replace("!", ".")
    sentences = [s.strip() for s in normalized.split(".") if len(s.strip().split()) >= 3]
    if not sentences:
        return False
    counts = {}
    for s in sentences:
        counts[s] = counts.get(s, 0) + 1
        if counts[s] >= 4:
            return True
    return False


def _is_valid(text: str) -> bool:
    """Returns True if transcript looks like a meaningful utterance/question."""
    raw = text.strip().lower()
    cleaned = raw.rstrip(".,!?…")
    if cleaned in FILLER_TOKENS:
        return False
    if _is_excessively_repetitive(raw):
        return False

    words = cleaned.split()
    if len(words) >= MIN_TRANSCRIPT_WORDS:
        return True

    # Allow short genuine questions like "What are embeddings?"
    if len(words) >= 2 and raw.endswith("?"):
        return True
    if len(words) >= 2 and words[0] in QUESTION_STARTERS:
        return True
    return False


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

# Hallucination gates — Whisper invents fluent text when fed music / reels /
# ambient noise instead of speech. These per-segment signals catch it. Tunable
# via env for users on noisier system-audio setups.
_NO_SPEECH_MAX   = float(os.getenv("WHISPER_NO_SPEECH_MAX", "0.6"))   # drop seg if P(no speech) above this
_AVG_LOGPROB_MIN = float(os.getenv("WHISPER_AVG_LOGPROB_MIN", "-0.9"))  # drop seg below this confidence


TRANSCRIBE_PROVIDER = os.getenv("TRANSCRIBE_PROVIDER", "groq").strip().lower()
GROQ_WHISPER_MODEL  = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
_groq_asr_client = None
LAST_ASR = {"ms": 0.0, "provider": ""}   # read by the pipeline's timing log


def _gate_and_clean(segments) -> str:
    """Keep only segments Whisper is confident are real speech, then clean.

    Works for faster-whisper segment objects and Groq verbose_json dicts.
    This is what rejects music/reels/ambient captured from system audio: such
    segments come back with high no_speech_prob and/or very low avg_logprob.
    """
    kept = []
    for seg in segments:
        get = (seg.get if isinstance(seg, dict) else lambda k, d=None: getattr(seg, k, d))
        nsp = get("no_speech_prob", 0.0) or 0.0
        alp = get("avg_logprob", 0.0) or 0.0
        text = (get("text", "") or "").strip()
        if nsp > _NO_SPEECH_MAX or alp < _AVG_LOGPROB_MIN:
            print(f"[AUDIO] Dropped non-speech segment "
                  f"(no_speech={nsp:.2f}, logprob={alp:.2f}): '{text[:50]}'")
            continue
        kept.append(text)
    raw = " ".join(kept).strip()
    return _apply_cs_corrections(_clean_transcript(raw))


def _transcribe_groq(audio: np.ndarray) -> str:
    """Transcribe with Groq's hosted Whisper (large-v3-turbo): far more accurate
    on technical vocabulary than the local base.en model, and still fast."""
    global _groq_asr_client
    import io, wave
    if _groq_asr_client is None:
        from groq import Groq
        _groq_asr_client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=8.0, max_retries=0)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE); w.writeframes(pcm)
    t0 = time.perf_counter()
    resp = _groq_asr_client.audio.transcriptions.create(
        file=("utterance.wav", buf.getvalue()),
        model=GROQ_WHISPER_MODEL,
        language="en",
        prompt=INITIAL_PROMPT[:800],
        response_format="verbose_json",
        temperature=0.0,
    )
    data = resp if isinstance(resp, dict) else resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    segments = data.get("segments") or [{"text": data.get("text", "")}]
    LAST_ASR.update(ms=(time.perf_counter() - t0) * 1000, provider="groq")
    print(f"[AUDIO] Groq {GROQ_WHISPER_MODEL} {LAST_ASR['ms']:.0f}ms")
    return _gate_and_clean(segments)


def _transcribe(audio: np.ndarray) -> str:
    """Transcribe a complete utterance captured by the VAD loop.

    Uses Groq's hosted Whisper when TRANSCRIBE_PROVIDER=groq (default) and a
    GROQ_API_KEY is set, and falls back to the local faster-whisper model on
    any error or when offline.
    """
    if TRANSCRIBE_PROVIDER == "groq" and os.getenv("GROQ_API_KEY"):
        try:
            return _transcribe_groq(audio)
        except Exception as e:
            print(f"[AUDIO] Groq transcription failed ({type(e).__name__}: {e}); using local Whisper")
    return _transcribe_local(audio)


def _transcribe_local(audio: np.ndarray) -> str:
    """Transcribe with the local faster-whisper model (CPU, int8)."""
    model = _get_whisper_model()
    _t_local = time.perf_counter()

    segments, _info = model.transcribe(
        audio,
        language="en",
        beam_size=1,                    # greedy — 40% faster than beam=3, negligible WER δ with initial_prompt
        temperature=0.0,
        patience=1.0,
        initial_prompt=INITIAL_PROMPT,
        condition_on_previous_text=False,
        no_speech_threshold=0.50,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        suppress_blank=True,
        vad_filter=False,               # we run our own VAD
        word_timestamps=False,
    )

    result = _gate_and_clean(segments)
    LAST_ASR.update(ms=(time.perf_counter() - _t_local) * 1000, provider="local")
    return result


# ---------------------------------------------------------------------------
# Main VAD capture loop
# ---------------------------------------------------------------------------

def start_capture(callback: Callable[[str], None], stop_event: threading.Event,
                  on_speech_start=None, on_speech_end=None) -> None:
    """
    Runs continuously. Uses sounddevice.InputStream (non-blocking callback) to
    feed 32ms audio blocks into a queue. The main loop runs a VAD state machine
    to detect utterance start and end, then transcribes the complete utterance.

    Args:
        callback:   Called with the transcribed text of each complete utterance.
        stop_event: Set by pipeline to stop cleanly.
    """
    _get_whisper_model()   # pre-load before starting capture

    device_spec = os.getenv("CLUTCH_INPUT_DEVICE")
    use_sck = _is_sck_spec(device_spec)

    global SPEECH_THRESHOLD, SILENCE_THRESHOLD

    if use_sck:
        # ---- ScreenCaptureKit system-audio backend (routing-free) ----
        # No PortAudio device, no loopback routing, no noise calibration:
        # SCK audio is clean digital PCM already resampled to 16 kHz by the
        # backend, so the VAD path sees stream_sr == SAMPLE_RATE. Keep the
        # module's fixed default thresholds (no mic to calibrate against).
        stream_sr = SAMPLE_RATE
        stream_ch = 1
        print("[AUDIO] Input mode: ScreenCaptureKit system audio (no PortAudio device)")
        print(f"[AUDIO] Thresholds  — speech > {SPEECH_THRESHOLD:.4f} | silence < {SILENCE_THRESHOLD:.4f} (fixed, no calibration)")
        print(f"[AUDIO] Silence gate — {SILENCE_BLOCKS} blocks = {SILENCE_BLOCKS/_BLOCKS_PER_SEC:.1f}s | max utterance = {MAX_SPEECH_BLOCKS/_BLOCKS_PER_SEC:.0f}s")
    else:
        # ---- Input device (mic, BlackHole, WASAPI loopback, etc.) ----
        try:
            device_id = resolve_input_device(device_spec)
        except ValueError as e:
            print(f"[AUDIO] {e}")
            raise

        # Loopback capture: auto-route system output to the Multi-Output Device
        # and prove the chain with a chime self-test BEFORE the interview starts.
        if device_id is not None:
            from audio.routing import ensure_loopback_routing, is_loopback_spec
            if is_loopback_spec(device_spec):
                ensure_loopback_routing(device_id)

        stream_sr, stream_blocksize, stream_ch = _probe_input_stream(device_id)
        if device_id is not None:
            label = sd.query_devices(device_id)["name"]
            print(f"[AUDIO] Capturing from device [{device_id}] {label}")
        else:
            print("[AUDIO] Capturing from PortAudio default input device")
        if stream_sr != SAMPLE_RATE:
            print(f"[AUDIO] Resampling {stream_sr} Hz → {SAMPLE_RATE} Hz for VAD / Whisper")

        # ---- Adaptive noise calibration ----
        # Measure actual ambient noise floor and set thresholds relative to it.
        # This fixes environments where background noise > fixed SILENCE_THRESHOLD.
        print(f"[AUDIO] Calibrating noise floor ({_CALIB_SECONDS}s) …")
        if device_id is not None:
            print("[AUDIO]   Non-default input: if this is Meet/Chrome loopback, pause playback briefly for a cleaner noise floor, if you can.")
        calib_frames = int(_CALIB_SECONDS * stream_sr)
        try:
            calib_audio = sd.rec(
                calib_frames,
                samplerate=stream_sr,
                channels=stream_ch,
                dtype="float32",
                blocking=True,
                device=device_id,
            )
            calib_audio = _to_mono_float32(calib_audio)
        except Exception as e:
            print(f"[AUDIO] Calibration record failed: {e}")
            raise
        if stream_sr != SAMPLE_RATE:
            calib_audio = _resample_audio(calib_audio, stream_sr, SAMPLE_RATE)
        noise_rms = _rms(calib_audio)
        SILENCE_THRESHOLD = max(noise_rms * _SILENCE_MULTIPLIER, _MIN_SILENCE_T)
        SPEECH_THRESHOLD  = max(noise_rms * _SPEECH_MULTIPLIER,  _MIN_SPEECH_T)
        print(f"[AUDIO] Noise floor: {noise_rms:.4f} RMS")
        print(f"[AUDIO] Thresholds  — speech > {SPEECH_THRESHOLD:.4f} | silence < {SILENCE_THRESHOLD:.4f}")
        print(f"[AUDIO] Silence gate — {SILENCE_BLOCKS} blocks = {SILENCE_BLOCKS/_BLOCKS_PER_SEC:.1f}s | max utterance = {MAX_SPEECH_BLOCKS/_BLOCKS_PER_SEC:.0f}s")

    # Try to load GRU VAD (falls back to RMS if model not trained yet)
    gru_vad = GRUVADRunner()

    audio_q: queue.Queue         = queue.Queue()
    recent_transcripts: Deque[str] = deque(maxlen=DEDUP_HISTORY)

    def _audio_callback(indata, frames, time_info, status):
        """sounddevice callback — runs in audio thread, must be fast."""
        if status:
            print(f"[AUDIO] PortAudio: {status}")
        mono = _to_mono_float32(indata)
        if stream_sr != SAMPLE_RATE:
            mono = _resample_audio(mono, stream_sr, SAMPLE_RATE)
        audio_q.put(mono)

    # VAD state
    # (shared by both the PortAudio and ScreenCaptureKit backends)
    state:          str        = WAITING
    speech_blocks:  list       = []
    pre_buffer:     deque      = deque(maxlen=PRE_BUFFER_BLOCKS)
    silence_count:  int        = 0
    speech_count:   int        = 0

    def _finalize_utterance():
        """Process accumulated speech_blocks as a complete utterance."""
        nonlocal state, speech_blocks, silence_count, speech_count
        if speech_count >= MIN_SPEECH_BLOCKS:
            audio = np.concatenate(speech_blocks).astype(np.float32)
            audio = _normalize(audio)

            t0 = time.perf_counter()
            transcript = _transcribe(audio)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if not transcript:
                print(f"[AUDIO] Empty transcript ({elapsed_ms:.0f}ms) — skipping.")
            elif not _is_valid(transcript):
                print(f"[AUDIO] ({elapsed_ms:.0f}ms) '{transcript}' — too short/filler, skipping.")
            else:
                # Deduplication
                is_dup = any(_similarity(transcript, prev) > DEDUP_SIMILARITY
                             for prev in recent_transcripts)
                if is_dup:
                    print(f"[AUDIO] ({elapsed_ms:.0f}ms) Duplicate — skipping.")
                else:
                    print(f"[AUDIO] ({elapsed_ms:.0f}ms) '{transcript}'")
                    recent_transcripts.append(transcript)
                    callback(transcript)

        # Reset state
        state         = WAITING
        speech_blocks = []
        silence_count = 0
        speech_count  = 0

        # Signal end-of-utterance (valid or not) so the merge layer can arm its
        # "interviewer finished talking" timer.
        if on_speech_end is not None:
            try:
                on_speech_end()
            except Exception as e:
                print(f"[AUDIO] on_speech_end error: {e}")

    def _run_vad_loop():
        """
        Consume 16 kHz mono float32 blocks from audio_q and run the VAD state
        machine. Source-agnostic: whatever feeds audio_q (sounddevice callback
        or the ScreenCaptureKit backend) drives this identically.
        """
        nonlocal state, speech_blocks, silence_count, speech_count
        while not stop_event.is_set():
            try:
                block = audio_q.get(timeout=0.05)
            except queue.Empty:
                continue

            rms = _rms(block)

            # GRU VAD decision (if model loaded), else fall back to RMS
            if gru_vad.available:
                is_speech_frame = gru_vad.is_speech(block)
            else:
                is_speech_frame = rms >= SPEECH_THRESHOLD

            if state == WAITING:
                pre_buffer.append(block)
                if is_speech_frame:
                    # Speech onset detected
                    state         = SPEAKING
                    speech_blocks = [b.copy() for b in pre_buffer]   # include pre-roll
                    speech_count  = len(speech_blocks)
                    silence_count = 0
                    vad_type = "GRU" if gru_vad.available else f"RMS={rms:.3f}"
                    print(f"[AUDIO]  Speech detected ({vad_type})")
                    # Interviewer started talking → hold any pending merge flush.
                    if on_speech_start is not None:
                        try:
                            on_speech_start()
                        except Exception as e:
                            print(f"[AUDIO] on_speech_start error: {e}")

            elif state == SPEAKING:
                speech_blocks.append(block)
                speech_count += 1

                # For silence detection in SPEAKING state, use RMS (more stable for trailing)
                if rms < SILENCE_THRESHOLD:
                    silence_count += 1
                    if silence_count >= SILENCE_BLOCKS:
                        # Sustained silence → end of utterance
                        dur_s = speech_count / _BLOCKS_PER_SEC
                        print(f"[AUDIO] 🔇  Silence detected — utterance {dur_s:.1f}s, transcribing ...")
                        _finalize_utterance()
                else:
                    silence_count = 0   # reset on any speech

                # Force-finalize if utterance is too long
                if speech_count >= MAX_SPEECH_BLOCKS:
                    print(f"[AUDIO] ⏱️  Max duration reached — force-finalizing ...")
                    _finalize_utterance()

    print(f"[AUDIO] VAD capture ready — listening for speech ...")

    if use_sck:
        # ---- ScreenCaptureKit system-audio source ----
        # The backend pushes 16 kHz mono float32 blocks straight into audio_q.
        from audio.system_capture import SystemAudioCapture

        sck_capture = SystemAudioCapture()
        if not sck_capture.start(on_block=audio_q.put, stop_event=stop_event):
            print("[AUDIO] ScreenCaptureKit capture failed to start — aborting audio capture.")
            return
        print("[AUDIO] Capturing SYSTEM AUDIO via ScreenCaptureKit (no routing needed) ✓")
        try:
            _run_vad_loop()
        finally:
            sck_capture.stop()
    else:
        # ---- PortAudio (mic / loopback) source ----
        with sd.InputStream(
            device=device_id,
            samplerate=stream_sr,
            channels=stream_ch,
            dtype="float32",
            blocksize=stream_blocksize,
            callback=_audio_callback,
            latency="low",
        ):
            _run_vad_loop()
