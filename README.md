# ⚡ Dash

**Dash through the interview.** A real-time interview copilot that listens to the call, transcribes the interviewer's questions, retrieves your own context, and shows concise, well-structured answers in a clean, stealth floating overlay.

- Listens to system audio (ScreenCaptureKit) — no loopback device needed
- Answers spoken questions automatically; on-demand hotkeys for selected text, screen regions, and full-screen screenshots (with image memory)
- Groq + Gemini with live switching (`⌘⇧1` / `⌘⇧2`), grounded in your resume + notes via RAG
- macOS stealth overlay: hidden from screen share, floats over full-screen apps, never steals focus, draggable

---

## What It Does

Dash runs this online pipeline:

1. Capture audio from your selected input device (mic or loopback).
2. Detect speech segments (RMS VAD; optional GRU VAD model if trained).
3. Transcribe with Groq's hosted `whisper-large-v3-turbo` (accurate on technical terms), falling back to local Faster-Whisper (`base.en`, CPU int8) when offline or on error. Set `TRANSCRIBE_PROVIDER=local` to stay fully local.
4. Classify transcript as `technical_question`, `personal_behavioral`, or `noise`.
5. Retrieve supporting context from ChromaDB (+ optional reranker).
6. Generate short interview-ready guidance via Groq (`openai/gpt-oss-120b`, low reasoning effort) with Gemini and Ollama fallback.
7. Stream output to a floating PyQt5 overlay.

---

## Key Components

- `pipeline.py` — app entry point and orchestration
- `audio/capture.py` — capture + VAD + transcription
- `audio/devices.py` — input device resolution (`--list-devices` support)
- `classifier/predict.py` — BiLSTM/MLP classifier inference
- `rag/retriever.py` — Chroma retrieval + rerank hook
- `llm/hint_gen.py` — prompting and Groq/Ollama generation
- `ui/overlay.py` — stealth/demo overlay behavior

---

## Setup

### 1) Install dependencies

```bash
git clone https://github.com/m-faizananwar/dash.git
cd dash
pip install -r requirements.txt
```

### 2) Configure environment

```bash
cp .env.example .env
```

Update `.env` with your values:

- `GROQ_API_KEY` — required for Groq
- `LLM_MODEL` — defaults to `openai/gpt-oss-120b` (Groq retired `llama-3.3-70b-versatile` for free/developer keys on 16 Aug 2026)
- `GROQ_VISION_MODEL` — defaults to `qwen/qwen3.8-27b` (replaces the retired `llama-4-scout`)
- `GROQ_REASONING_EFFORT` — `low` (default, fastest), `medium` or `high` for gpt-oss
- `CLUTCH_INPUT_DEVICE` — optional input selector (e.g. `blackhole`)
- `OVERLAY_DEMO_MODE`
  - `0` = stealth (hidden from screen capture on macOS)
  - `1` = demo mode (capture-visible)
- `MIN_CLASSIFIER_CONFIDENCE` — default `65`

---

## Audio Input Modes

### Default mic mode

Leave `CLUTCH_INPUT_DEVICE` unset (or set to `default`/`mic`).

### System-audio mode via ScreenCaptureKit (macOS 13+, routing-free — recommended)

The simplest way to capture the interviewer's voice on macOS: no BlackHole, no
Microsoft Teams Audio, no Multi-Output Device, no output re-routing.
ScreenCaptureKit taps **all** system audio directly at the OS level.

```bash
CLUTCH_INPUT_DEVICE=system   # also accepts: systemaudio, screencapturekit, sck
```

Then grant **Screen Recording** to the terminal/app that runs `python pipeline.py`
(System Settings → Privacy & Security → Screen Recording) and restart — the same
permission the `Cmd+Shift+I` region capture already needs. On startup you'll see:

```
[AUDIO] Capturing SYSTEM AUDIO via ScreenCaptureKit (no routing needed) ✓
```

Dash's own overlay/chime audio is excluded from the capture
(`excludesCurrentProcessAudio`), so it never feeds back into the transcriber.
If the permission is missing, Dash prints the exact fix and exits the audio
path cleanly. Requires macOS 13 (Ventura) or newer; on older macOS use the
loopback mode below.

### Meeting/browser loopback mode (recommended for Meet/Zoom playback)

List devices:

```bash
python audio/capture.py --list-devices
```

Then set `CLUTCH_INPUT_DEVICE` to a matching name fragment or index.

> **Startup self-test:** when `CLUTCH_INPUT_DEVICE` points at a loopback device
> (`teams`, `blackhole`, …), the pipeline plays a soft chime at startup and
> verifies it arrives on the loopback — `[ROUTING] ... PASS ✓` means every sound
> playing on this Mac reaches Dash. On `FAIL ✗` it prints the exact fix. Never
> start an interview without seeing PASS.

#### macOS (Microsoft Teams Audio — no install needed)

If the Microsoft Teams driver is installed, its virtual device works as a
loopback: create a Multi-Output Device (Audio MIDI Setup) containing **your
current headset** + **Microsoft Teams Audio** (volume up), select it in
System Settings → Sound → Output, and set `CLUTCH_INPUT_DEVICE=teams`.

#### macOS (BlackHole 2ch)

1. Install [BlackHole 2ch](https://existential.audio/blackhole/).
2. In **Audio MIDI Setup**, create a **Multi-Output Device** with:
   - BlackHole 2ch
   - your speakers/headphones
3. In **System Settings → Sound → Output**, select that Multi-Output device.
4. Set `.env`:
   - `CLUTCH_INPUT_DEVICE=blackhole`

#### Windows

Use Stereo Mix (or equivalent loopback input), then set `CLUTCH_INPUT_DEVICE` accordingly.

---

## Data and Model Prep

Add personal/context documents:

- `data/notes/` — notes/docs
- `data/code/` — code files
- `data/resume/` — resume context
- `data/profile.md` — short bio used when retrieval is unavailable
- `data/stories.md` — real stories for behavioral answers (one per line)

These personal files are gitignored and stay on your machine.

Build vector DB and (optionally) retrain models:

```bash
python ingest/ingest.py
python classifier/train.py
python classifier/lstm_classifier.py
python classifier/finetune_embeddings.py
```

---

## Run

```bash
python pipeline.py
```

Expected startup signals:

- `[UI] Overlay mode: DEMO (capture-visible)` or `STEALTH (capture-hidden)`
- `[PIPELINE] Prerequisites OK`
- `[PIPELINE] Hotkey listener started ✓`
- `[AUDIO] VAD capture ready — listening for speech ...`

---

## Hotkey Screen Queries (Gemini)

Beyond listening to audio, Dash answers on demand from anything on your screen.
By default queries go to **Groq** (sub-second; `openai/gpt-oss-120b` for text,
`qwen/qwen3.8-27b` for screenshots) with **Google Gemini** as automatic fallback —
set `HOTKEY_PROVIDER=gemini` to flip the order. Answers stream into the same overlay.

| Hotkey | Action |
| --- | --- |
| `Cmd+Shift+G` | Select any text on screen, then press this — Dash copies the selection and answers it. |
| `Cmd+Shift+I` | Drag-select a screen region — the image (code, diagram, question) is sent to Gemini. |
| `Cmd` `Cmd` (double-tap) | Re-show the previous answer in full — useful when it auto-hid before you finished reading. |

Configure in `.env`:

- `GEMINI_API_KEY` — required for hotkey queries (get one at https://aistudio.google.com/apikey)
- `GEMINI_MODEL` — default `gemini-3.1-pro-preview`
- `HOTKEY_TEXT` / `HOTKEY_IMAGE` — remap the chords (pynput syntax, e.g. `<cmd>+<shift>+g`)

### Conversation memory

Dash keeps the last `MEMORY_MAX_TURNS` (default 5) Q&A pairs and shares them
across **all** inputs — spoken questions, `Cmd+Shift+G`, and `Cmd+Shift+I`. So a
follow-up like *"and how would you optimize that?"* is answered in context.
Audio hints use Groq (fast); hotkey queries use Gemini; both read/write the same memory.

Memory now **persists across restarts**: it's mirrored to `MEMORY_FILE`
(default `./db/session_memory.json`, gitignored) and resumed on launch if the
last activity was within `MEMORY_SESSION_TTL_MINUTES` (default 120) — otherwise
it starts fresh. Press `Cmd+Shift+X` (`HOTKEY_CLEAR`) any time to wipe it and
get a clean slate. Set `MEMORY_PERSIST=0` to disable disk persistence entirely.

### Answer history and session log

- `Ctrl+Shift+←` / `Ctrl+Shift+→` step through the last 100 answers (moved off `Cmd+←/→` so line start/end keeps working in other apps).
- Every question and answer is also appended to `data/session_log.md` (gitignored), so a whole practice session can be read back in order. Disable with `SESSION_LOG=0`.

### Install notes

- Use Python 3.12 (`python3.12 -m venv .venv`). Some pinned packages have no wheels for 3.14 yet.
- `PyQt5>=5.15.11` is required on Apple Silicon (5.15.9 has no arm64 wheel).

### Required macOS permissions

Grant these to the terminal/app that runs `python pipeline.py`
(**System Settings → Privacy & Security**):

- **Accessibility** — global hotkeys + the simulated `Cmd+C` used to grab the selection
- **Input Monitoring** — global hotkey listener
- **Screen Recording** — region capture for `Cmd+Shift+I`

If a hotkey does nothing, the first culprit is a missing permission above.

---

## Demo vs Stealth Overlay

- **Class demo:** set `OVERLAY_DEMO_MODE=1`, and share entire screen if your meeting app excludes floating overlays in window-only share.
- **Interview stealth:** set `OVERLAY_DEMO_MODE=0` (macOS applies `NSWindowSharingNone`).

---

## Fallback Behavior

- If Groq key is missing/invalid, app falls back to local Ollama.
- If Ollama is not running, app returns a safe generic fallback response.

Start Ollama fallback:

```bash
ollama pull llama3.2:3b
ollama serve
```

---

## Evaluation (Optional)

```bash
python eval/eval_retrieval.py
python eval/eval_latency.py
```
