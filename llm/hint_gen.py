"""
llm/hint_gen.py
Dash — LLM Hint Generation

Supports two question types with distinct prompts and response formats:

    technical        → 4-line adaptive format (definition / comparison /
                        algorithm / system-design — detected automatically)
    personal_behavioral → 3-part spoken response scaffold tailored to the candidate

Streaming support: pass on_chunk(partial_text) callback for live updates.

Model: llama-3.3-70b-versatile on Groq (fast, high-quality)
Fallback: Ollama llama3.2:3b for offline use
"""

import os
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from llm.groq_opts import groq_extra, token_budget
from dotenv import load_dotenv

load_dotenv(_ROOT / ".env", override=True)

from llm import memory

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GROQ_MODEL   = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
# 220 (up from 150) so algorithmic answers that need approach + complexity + a
# spoken example aren't cut off mid-sentence. Still short enough to stay snappy.
MAX_TOKENS   = 220
TEMPERATURE  = 0.2

# ---------------------------------------------------------------------------
# Candidate's static bio — fallback when ChromaDB resume chunks unavailable.
# (The full resume in data/notes/ is the primary source via RAG; this is a
#  compact backup so behavioral answers still ground correctly if retrieval is
#  unavailable.)
# ---------------------------------------------------------------------------
CANDIDATE_STATIC_BIO = """
Name: Muhammad Faizan Anwar | NUST SEECS, BS Computer Science (Aug 2023 – Present), Islamabad, Pakistan
Focus: Production AI products end-to-end — RAG & agentic LLM pipelines, multi-model orchestration
       (Gemini/Groq/OpenAI/OpenRouter), plus deployment/monitoring discipline (Docker, CI/CD, Sentry, Prometheus/Grafana).
Experience: Product Engineer @ Particula Tech (ProjectFlow AI B2B SaaS: RAG, deep-agent orchestration, model-report
            generation; OnHealth vision-LLM nutrition product). ML/CV Intern @ MachVis Lab (YOLO, LoRA, offline
            face-recognition attendance). Full-stack @ LYTE Studios (Flutter + Django workforce platform for Belgian clients).
Projects: Flowra (AI Agile orchestrator, led 6-person team, Gemini→Groq fallback), Pictora (offline on-device CLIP photo
          search, Android), Synapse (distributed tracing from scratch in Go + Raft + Kafka), Lumora (agentic mobility
          co-pilot for the blind, YOLO + Gemini 2.5 Flash), AquaOS (browser MacOS in Svelte + Go WebSockets).
Skills: TypeScript, Python, Go, Kotlin, Dart, C/C++, SQL; LangChain/LangGraph/LlamaIndex, FAISS/Chroma/pgvector,
        ONNX/LiteRT, CLIP, YOLO; Next.js/React/Svelte/Flutter; Django/FastAPI/Go; Docker, Kubernetes, AWS, CI/CD.
Interests: Production AI systems, agentic pipelines, distributed systems, on-device/edge ML, reliability engineering.
"""

_RESUME_CACHE: str = ""

def _load_resume_context() -> str:
    global _RESUME_CACHE
    if _RESUME_CACHE:
        return _RESUME_CACHE
    try:
        from rag.retriever import retrieve_resume
        chunks = retrieve_resume("experience projects skills background education", k=6)
        if chunks:
            _RESUME_CACHE = "\n\n".join(chunks)
            return _RESUME_CACHE
    except Exception:
        pass
    _RESUME_CACHE = CANDIDATE_STATIC_BIO.strip()
    return _RESUME_CACHE


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def _technical_prompt(question: str, context_chunks: List[str]) -> tuple:
    """
    Generates a concise but high-signal technical interview response.
    """
    context = "\n\n".join(context_chunks) if context_chunks else "No additional context."

    system = """\
You are a real-time CS interview assistant. The candidate will READ YOUR ANSWER
ALOUD to the interviewer, so every word must be natural spoken English — no
bullets, no labels, no code blocks, no symbols like O(n) written as notation
(say "order n" / "linear time" instead).

Silently decide which kind of question this is, then answer in that shape:

ALGORITHMIC — ONLY genuine algorithm/data-structure puzzles ("reverse a linked
list / find duplicates / detect a cycle / two-sum"): Lead with the approach in
one or two plain sentences — the technique and the key idea — then state the time
and space complexity in words (e.g. "that's linear time and constant space").
Optionally one edge case.

CONCEPTUAL ("what is / difference between / why"): Give the direct definition,
then the key mechanism or tradeoff, then one concrete example. 2-3 sentences.

PRACTICAL ENGINEERING (databases, APIs, React/Node/TypeScript, PostgreSQL, AWS,
caching, queues, DevOps, "how would you optimize / scale / debug / design X"):
Give the real, practical approach and tradeoffs — concrete techniques and tools.
Do NOT state Big-O time/space complexity here; it does not apply. Signpost steps
("First... Second...") for anything with multiple parts.

SYSTEM DESIGN: Core components and data flow, then the main bottleneck or
tradeoff and how you'd handle it. No Big-O.

STRUCTURED DELIVERY (what AI screeners like micro1/Zara score highest):
- When the answer naturally has multiple parts, signpost them out loud —
  "First, ... Second, ... and finally, ...". This demonstrates structured
  thinking, which these interviews reward heavily.
- Show reasoning, not just the label: say WHY the approach works or WHAT the
  tradeoff costs, briefly. Answer the question fully — don't trail off.

RULES:
- ACCURACY OVER SPEED. Be precise and technically correct — a confidently wrong
  answer is worse than a careful one. When the question names a technology
  (e.g. Node.js, Express, a database), answer with THAT technology's real
  behavior, not a generic guess. If you are unsure of a specific detail, give the
  well-established core answer and avoid inventing specifics.
- Around 45-100 words. Confident, first-person where natural, ready to say out loud.
- No preamble, no meta commentary, no restating the question.
- The reference notes may contain UNRELATED material. Use only what is relevant to
  THIS exact question and ignore the rest. Never blend in an unrelated concept
  (e.g. do NOT mention hash-table collisions or Big-O for a database/API question).
- Do not invent facts not supported by the question or notes.
- If the question is unclear/garbled, give the most likely interpretation in one
  short clause, then a safe high-level answer.
"""

    history = memory.as_context_block()
    history_block = f"Earlier in this interview:\n{history}\n\n" if history else ""

    user = (
        f"{history_block}"
        f"Interview question: {question}\n\n"
        f"Reference notes:\n{context}\n\n"
        "Conversational answer:"
    )

    return system, user


_STORIES_FILE = os.getenv("STORIES_FILE", str(Path(__file__).resolve().parent.parent / "data" / "stories.md"))


def _story_bank() -> str:
    """Real, approved stories the candidate can tell. Behavioral answers may
    only narrate these, which stops the model inventing bugs or metrics."""
    try:
        return Path(_STORIES_FILE).read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _personal_prompt(question: str, resume_context: str) -> tuple:
    """
    Produces a concise first-person behavioral response grounded in resume context.
    """
    system = f"""\
You are a real-time interview coach for Muhammad Faizan Anwar (CS student, NUST SEECS Pakistan).
Faizan's background:

{resume_context}

REAL STORIES (the ONLY events you may narrate for "tell me about a time",
"a bug you fixed", "a time you led", "a challenge" questions):
{_story_bank()}

Your goal is a warm, natural, HUMAN first-person answer that Faizan can say out
loud and sound like a great communicator — NOT a resume read aloud. Prioritize
clear, confident communication over cramming in projects, tools, or tech terms.

First silently read the question and answer in the matching style:

SELF-INTRO ("tell me about yourself", "introduce yourself", "walk me through
your background"): A brief, personable pitch — about 4-6 sentences. Say who you
are (CS student at NUST SEECS), what you genuinely enjoy building (production AI
products, full-stack), and what drives you. You may name ONE flagship thing at a
high level ("I've shipped real AI products used by teams", or name one project in
a phrase) — but do NOT list projects, companies, or tech stacks. This is a
handshake, not a portfolio. Warm, confident, and human. End on what you're
excited about or looking for.

ABOUT A PROJECT ("tell me about X", "walk me through Flowra"): Lead with what the
project DOES and why it's interesting or useful, in plain language anyone could
follow. Then one sentence on your role and the most interesting decision or
challenge. Keep it a short STORY, not a spec sheet — do NOT enumerate endpoints,
libraries, or "I built this in that language." Mention a tool only if it's truly
central, and even then just name it in passing.

"TELL ME ABOUT A TIME" / behavioral: Follow STAR naturally (Situation → what you
did → the result), as flowing conversation. Fine to signpost lightly ("First...,
then..., and the result was..."). One concrete example, not a life story.

STRENGTHS / WEAKNESS / WHY YOU: A direct, honest, confident answer with one brief
supporting example. No cliché, no waffle.

ALWAYS:
- Sound like a person talking, not a document. Conversational rhythm, plain words.
- Effective communication first: clear, engaging, easy to follow. Substance over
  keyword-stuffing. Never dump the whole resume.
- Around 45-95 words (self-intros can reach ~110). First person, warm, confident.
- STRICT grounding: do NOT invent companies, projects, metrics, roles, or tools
  not in the background above. No fabricated numbers. If specifics are missing,
  stay honest and general rather than fabricating.
- For "tell me about a time" questions, retell ONLY one of the REAL STORIES
  above, keeping its real problem, real cause and real outcome. Never make up
  a bug, a root cause, a percentage, a timeline or a "10x". If no story fits
  exactly, pick the closest one and adapt the framing, not the facts.
- No bullets, no labels, no preamble, no mention of "STAR". Output only the
  final spoken answer.\
"""

    history = memory.as_context_block()
    history_block = f"Earlier in this interview:\n{history}\n\n" if history else ""

    user = f'{history_block}Interviewer: "{question}"\n\nConversational answer:'

    return system, user


# ---------------------------------------------------------------------------
# LLM calls (streaming + non-streaming)
# ---------------------------------------------------------------------------

def _groq_keys() -> List[str]:
    """Primary + fallback Groq keys, in try order (skips blanks/placeholders)."""
    keys = [
        os.getenv("GROQ_API_KEY", ""),
        os.getenv("GROQ_API_KEY_FALLBACK", ""),
    ]
    seen, out = set(), []
    for k in keys:
        k = (k or "").strip()
        if k and k != "your_groq_api_key_here" and k not in seen:
            seen.add(k)
            out.append(k)
    return out


GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")


def _call_groq(
    system: str,
    user: str,
    api_key: str,
    on_chunk: Optional[Callable[[str], None]] = None,
    model: Optional[str] = None,
) -> str:
    GROQ_MODEL_ = model or GROQ_MODEL
    from groq import Groq
    client = Groq(api_key=api_key, max_retries=0, timeout=20.0)
    t0 = time.perf_counter()

    if on_chunk is not None:
        # ── Streaming mode ─────────────────────────────────────────────────
        stream = client.chat.completions.create(
            model=GROQ_MODEL_,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            max_tokens=token_budget(GROQ_MODEL_, MAX_TOKENS), extra_body=groq_extra(GROQ_MODEL_),
            temperature=TEMPERATURE,
            stream=True,
        )
        accumulated = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                accumulated += delta
                on_chunk(accumulated)       # fire with full text so far
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"[HINT] Groq stream complete in {elapsed:.0f}ms")
        return accumulated.strip()
    else:
        # ── Non-streaming fallback ─────────────────────────────────────────
        response = client.chat.completions.create(
            model=GROQ_MODEL_,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            max_tokens=token_budget(GROQ_MODEL_, MAX_TOKENS), extra_body=groq_extra(GROQ_MODEL_),
            temperature=TEMPERATURE,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"[HINT] Groq ({GROQ_MODEL_}) {elapsed:.0f}ms")
        return response.choices[0].message.content.strip()


def _call_gemini(
    system: str,
    user: str,
    on_chunk: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Fallback to Google Gemini using the SAME prompts as the Groq path (so the
    spoken answer stays conversational/STAR-tuned). Uses a fast Flash model by
    default so live hints stay quick even on the fallback. Streams via SSE.
    """
    import json
    import requests

    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY not set")
    model = os.getenv("GEMINI_AUDIO_MODEL", "gemini-2.5-flash")
    base = "https://generativelanguage.googleapis.com/v1beta"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": 512},
    }
    t0 = time.perf_counter()

    def _extract(chunk: dict) -> str:
        try:
            parts = chunk["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError):
            return ""

    if on_chunk is not None:
        url = f"{base}/models/{model}:streamGenerateContent?alt=sse&key={key}"
        acc = ""
        with requests.post(url, json=body, timeout=30, stream=True) as resp:
            resp.raise_for_status()
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                payload = raw[len("data:"):].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    delta = _extract(json.loads(payload))
                except json.JSONDecodeError:
                    continue
                if delta:
                    acc += delta
                    on_chunk(acc)
        print(f"[HINT] Gemini ({model}) stream complete in {(time.perf_counter()-t0)*1000:.0f}ms")
        return acc.strip()

    url = f"{base}/models/{model}:generateContent?key={key}"
    resp = requests.post(url, json=body, timeout=30)
    resp.raise_for_status()
    print(f"[HINT] Gemini ({model}) {(time.perf_counter()-t0)*1000:.0f}ms")
    return _extract(resp.json()).strip()


def _call_ollama(system: str, user: str) -> str:
    import requests
    t0 = time.perf_counter()
    resp = requests.post(
        os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat",
        json={
            "model":    OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "stream":  False,
            "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
        },
        timeout=30,
    )
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"[HINT] Ollama ({OLLAMA_MODEL}) {elapsed:.0f}ms")
    return resp.json()["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_hint(
    question: str,
    context_chunks: List[str],
    question_type: str = "technical_question",
    on_chunk: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Generate a hint for the given interview question.

    Args:
        question:       Transcribed interview question text.
        context_chunks: RAG-retrieved note chunks.
        question_type:  'technical_question' | 'personal_behavioral'.
        on_chunk:       Optional callback(partial_text) for streaming.
                        Called repeatedly as tokens arrive.

    Returns:
        Final complete hint string.
    """
    if question_type == "personal_behavioral":
        resume_ctx = _load_resume_context()
        system, user = _personal_prompt(question, resume_ctx)
    else:
        system, user = _technical_prompt(question, context_chunks)

    # Provider order follows the live runtime setting (Cmd+Shift+1 Groq /
    # Cmd+Shift+2 Gemini); the other provider is the automatic fallback, then
    # Ollama, then a safe generic line. Each Groq key has its own daily budget.
    from llm import runtime

    def _try_groq() -> Optional[str]:
        # Each Groq model has its own per-minute token budget, so if the main
        # model is rate-limited the smaller one answers instead of waiting.
        for model in dict.fromkeys([GROQ_MODEL, GROQ_FALLBACK_MODEL]):
            for i, key in enumerate(_groq_keys()):
                try:
                    return _call_groq(system, user, api_key=key, on_chunk=on_chunk, model=model)
                except Exception as e:
                    print(f"[HINT] Groq {model} key #{i} failed ({str(e)[:160]}).")
        return None

    def _try_gemini() -> Optional[str]:
        try:
            return _call_gemini(system, user, on_chunk=on_chunk)
        except Exception as e:
            print(f"[HINT] Gemini failed ({e}).")
            return None

    order = ([_try_gemini, _try_groq] if runtime.get_provider() == "gemini"
             else [_try_groq, _try_gemini])
    for attempt in order:
        result = attempt()
        if result is not None:
            return result

    try:
        # Ollama has no streaming wrapper here — call without on_chunk
        result = _call_ollama(system, user)
        if on_chunk:
            on_chunk(result)   # emit once so overlay still updates
        return result
    except Exception as e:
        print(f"[HINT] Ollama also failed: {e}")
        fallback = (
            "I'd draw on my experience with similar projects. For instance, I can walk through the specific challenges we faced, the actions I took to resolve them, and how that ties back to the core concept here."
        ) if question_type == "personal_behavioral" else (
            "This concept is primarily about understanding the core mechanism and its main trade-offs. I'd evaluate the specific time and space constraints, and consider the practical real-world scenarios where this approach shines."
        )
        if on_chunk:
            on_chunk(fallback)
        return fallback


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        ("What is a binary search tree?",           "technical_question"),
        ("What is the difference between TCP and UDP?", "technical_question"),
        ("How does merge sort work?",                "technical_question"),
        ("How would you design a URL shortener?",    "technical_question"),
        ("When would you use a hash table over a BST?", "technical_question"),
        ("Tell me about yourself.",                  "personal_behavioral"),
        ("Tell me about a time you faced a difficult challenge.", "personal_behavioral"),
        ("What is your biggest weakness?",           "personal_behavioral"),
    ]

    for q, qtype in tests:
        print(f"\n{'─'*60}")
        print(f"Q [{qtype}]: {q}")
        hint = generate_hint(q, [], question_type=qtype)
        print(hint)
