from __future__ import annotations

import json
import logging
import os
from typing import Any, List

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import TOOL_FUNCTIONS

try:
    from google_tools import GOOGLE_TOOL_FUNCTIONS
except Exception:
    GOOGLE_TOOL_FUNCTIONS = []

try:
    from study_rag import STUDY_RAG_TOOLS
except Exception:
    STUDY_RAG_TOOLS = []

try:
    from ml_insights import ML_TOOL_FUNCTIONS
except Exception:
    ML_TOOL_FUNCTIONS = []

load_dotenv()

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Multi-LLM config
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

SYSTEM_INSTRUCTION = """
Personal assistant. Be concise and accurate.
- Log activities: call log_daily_activity(activity, category, minutes). If category is omitted, call predict_activity_category(activity) first.
- 24h summary: call get_24h_summary and report totals, utilization/1440, unlogged.
- ML insights: call get_ml_productivity_insights when asked about peak hours, 7-day trends, forecasts, or productivity dips.
- Study notes: write structured Markdown, then call save_study_note(topic, content_md).
- Past notes search: call search_study_notes(query) before answering questions about what I previously studied.
- Instagram reply drafting: draft a natural, warm, casual 1-2 sentence English reply yourself, then call format_instagram_reply(sender, reply_text). Never use another tool to write the reply.
- Google tools: use create_google_doc_note/search_google_drive/list_calendar_events/create_calendar_event/list_recent_emails when asked.
If a tool returns status=error, explain briefly and give the fix.
""".strip()

_client: genai.Client | None = None
_active_provider: str = LLM_PROVIDER
_openai_clients: dict[str, Any] = {}

ALL_TOOL_FUNCTIONS = [*TOOL_FUNCTIONS, *GOOGLE_TOOL_FUNCTIONS, *ML_TOOL_FUNCTIONS]


def get_active_provider() -> str:
    return _active_provider


def set_active_provider(provider: str) -> str:
    global _active_provider
    provider = (provider or "").strip().lower()
    allowed = {"gemini", "groq", "openrouter", "ollama"}
    if provider not in allowed:
        raise ValueError(f"provider must be one of: {', '.join(sorted(allowed))}")
    _active_provider = provider
    return _active_provider


def _get_client() -> genai.Client:
    global _client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your environment or .env file.")
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def _get_openai_client(provider: str):
    """Return an OpenAI-compatible client for groq/openrouter/ollama."""
    from openai import OpenAI

    provider = provider.lower()
    if provider in _openai_clients:
        return _openai_clients[provider]

    if provider == "groq":
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set.")
        client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    elif provider == "openrouter":
        if not OPENROUTER_API_KEY:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        client = OpenAI(api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1")
    elif provider == "ollama":
        client = OpenAI(api_key=os.getenv("OLLAMA_API_KEY", "ollama"), base_url=OLLAMA_BASE_URL)
    else:
        raise ValueError(f"Unsupported OpenAI-compatible provider: {provider}")

    _openai_clients[provider] = client
    return client


def _model_for_provider(provider: str) -> str:
    if provider == "groq":
        return GROQ_MODEL
    if provider == "openrouter":
        return OPENROUTER_MODEL
    if provider == "ollama":
        return OLLAMA_MODEL
    return GEMINI_MODEL


def _is_quota_or_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    name = exc.__class__.__name__.lower()
    return (
        "429" in msg
        or "rate limit" in msg
        or "resource_exhausted" in msg
        or "quota" in msg
        or "too many requests" in msg
        or "ratelimit" in name
    )


def _run_agent_openai_compat(user_message: str, provider: str) -> str:
    """Text-only fallback via OpenAI-compatible providers (no Gemini tool schema)."""
    client = _get_openai_client(provider)
    model = _model_for_provider(provider)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTION + "\n(Note: tool calling may be unavailable on this provider; answer directly.)"},
            {"role": "user", "content": user_message.strip()},
        ],
        temperature=0.4,
    )
    text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    return text or "I couldn't generate a response."


def _run_agent_gemini(user_message: str, history: List[types.Content] | None = None) -> str:
    client = _get_client()
    trimmed_history = list(history or [])[-6:]
    contents: List[types.Content] = [
        *trimmed_history,
        types.Content(role="user", parts=[types.Part.from_text(text=user_message.strip())]),
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=ALL_TOOL_FUNCTIONS,
        temperature=0.4,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    response = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
    text = (response.text or "").strip()
    if text:
        return text
    parts_text: List[str] = []
    for cand in response.candidates or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", []) or []:
            part_text = getattr(part, "text", None)
            if part_text:
                parts_text.append(part_text)
    return "\n".join(parts_text).strip() or "I couldn't generate a response."


def run_agent(user_message: str, history: List[types.Content] | None = None) -> str:
    """Run the personal assistant agent. Gemini default; auto-fallback to Groq on 429/quota."""
    if not isinstance(user_message, str) or not user_message.strip():
        return "Please provide a non-empty message."

    provider = get_active_provider()
    try:
        if provider in {"groq", "openrouter", "ollama"}:
            # For explicit non-Gemini providers, use OpenAI-compatible text path.
            return _run_agent_openai_compat(user_message, provider)

        # Default Gemini path (tool calling + voice support elsewhere).
        return _run_agent_gemini(user_message, history=history)

    except Exception as exc:
        # Automatic fallback: Gemini quota/rate limit -> Groq (if configured).
        if provider == "gemini" and _is_quota_or_rate_limit_error(exc) and GROQ_API_KEY:
            logger.warning("Gemini quota/rate-limited; falling back to Groq: %s", exc)
            try:
                return _run_agent_openai_compat(user_message, "groq")
            except Exception:
                logger.exception("Groq fallback failed")
        logger.exception("Agent error")
        return f"Agent error: {exc}"


def run_agent_audio(audio_bytes: bytes, mime_type: str = "audio/ogg") -> str:
    """Run a voice command through Gemini (multimodal) with tools enabled."""
    if not audio_bytes:
        return "Empty audio message."

    # Voice tool-calling is Gemini-native here. If a non-Gemini provider is active,
    # we still try Gemini first for audio; if unavailable, return a clear message.
    try:
        client = _get_client()
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                    types.Part.from_text(
                        text=(
                            "Listen to this voice command (it may be in English or Hinglish), "
                            "execute any needed tools, and reply concisely in English."
                        )
                    ),
                ],
            )
        ]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=ALL_TOOL_FUNCTIONS,
            temperature=0.4,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        response = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
        text = (response.text or "").strip()
        if text:
            return text
        parts_text: List[str] = []
        for cand in response.candidates or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", []) or []:
                part_text = getattr(part, "text", None)
                if part_text:
                    parts_text.append(part_text)
        return "\n".join(parts_text).strip() or "I couldn't understand that voice note."
    except Exception as exc:
        if _is_quota_or_rate_limit_error(exc) and GROQ_API_KEY:
            # Groq fallback can't take this audio directly; ask user to retry as text.
            return "Gemini is rate-limited right now. Please send the command as text (I can auto-fallback to Groq for text)."
        logger.exception("Audio agent error")
        return f"Agent error: {exc}"

