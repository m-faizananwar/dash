"""Per-model request options for Groq.

Groq retired llama-3.3-70b-versatile and llama-4-scout for free and developer
keys in 2026. Their replacements are reasoning models: gpt-oss spends part of
the token budget thinking before it answers, and Qwen 3.8 can emit its thinking
inline. These helpers keep answers short and fast and keep the thinking out of
the overlay.
"""
import os


def is_reasoning_model(model: str) -> bool:
    m = (model or "").lower()
    return "gpt-oss" in m or "qwen" in m


def groq_extra(model: str) -> dict:
    m = (model or "").lower()
    if "gpt-oss" in m:
        return {"reasoning_effort": os.getenv("GROQ_REASONING_EFFORT", "low"),
                "include_reasoning": False}
    if "qwen" in m:
        return {"reasoning_format": "hidden"}
    return {}


def token_budget(model: str, base: int) -> int:
    # Reasoning tokens count against max_tokens, so leave room for them.
    return base + int(os.getenv("GROQ_REASONING_TOKENS", "512")) if is_reasoning_model(model) else base
