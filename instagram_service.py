from __future__ import annotations

import hashlib
import hmac
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sqlmodel import Session, select

from database import PendingIgReply, engine

load_dotenv()

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
META_APP_SECRET = (os.getenv("META_APP_SECRET") or "").strip()
IG_ACCESS_TOKEN = (os.getenv("IG_ACCESS_TOKEN") or "").strip()

DM_SYSTEM_PROMPT = """
You write Instagram DM replies for me.
Rules:
- Write a natural, warm, casual 1-2 sentence reply in English like a real human texting a friend.
- Match the tone, length, and phrasing style of my past approved replies when provided.
- No robotic greetings, no corporate language, no hashtags, no AI disclaimers.
- Do not mention that you are an AI.
- Output only the reply text.
""".strip()

_client: genai.Client | None = None
_http_client: httpx.AsyncClient | None = None

# In-memory cache of normalized embedding vectors keyed by PendingIgReply.id
_style_embedding_cache: Dict[int, np.ndarray] = {}


def _get_client() -> genai.Client:
    global _client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


async def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(timeout=10.0)
    return _http_client


async def close_http_client() -> None:
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
    _http_client = None


def verify_meta_signature(raw_body: bytes, signature_header: Optional[str]) -> bool:
    """Verify X-Hub-Signature-256 from Meta. Skip only if META_APP_SECRET is blank (dev)."""
    if not META_APP_SECRET:
        logger.warning("META_APP_SECRET is blank; skipping signature verification (dev only).")
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    provided = signature_header.split("=", 1)[1].strip()
    expected = hmac.new(META_APP_SECRET.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided, expected)


def _embed_texts(texts: List[str]) -> List[np.ndarray]:
    """Compute L2-normalized Gemini embeddings for a batch of texts."""
    if not texts:
        return []
    client = _get_client()
    res = client.models.embed_content(model=EMBEDDING_MODEL, contents=texts)
    vectors: List[np.ndarray] = []
    for emb in res.embeddings or []:
        arr = np.asarray(emb.values, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        vectors.append(arr / norm if norm > 0 else arr)
    return vectors


def _retrieve_style_examples(incoming_text: str, top_k: int = 3) -> List[Tuple[str, str]]:
    """Retrieve up to top_k past approved/sent Instagram replies closest to incoming_text."""
    try:
        with Session(engine) as session:
            sent_rows = session.exec(
                select(PendingIgReply)
                .where(PendingIgReply.status == "sent")
                .order_by(PendingIgReply.created_at.desc())
                .limit(100)
            ).all()

        if not sent_rows:
            return []

        # Embed only rows not yet cached in memory.
        missing_rows = [
            r for r in sent_rows if r.id is not None and r.id not in _style_embedding_cache and (r.incoming_text or "").strip()
        ]
        if missing_rows:
            missing_vecs = _embed_texts([r.incoming_text.strip() for r in missing_rows])
            for row, vec in zip(missing_rows, missing_vecs):
                if row.id is not None:
                    _style_embedding_cache[row.id] = vec

        query_vecs = _embed_texts([incoming_text])
        if not query_vecs:
            return []
        q_vec = query_vecs[0]

        scored: List[Tuple[float, PendingIgReply]] = []
        for row in sent_rows:
            if row.id is None:
                continue
            vec = _style_embedding_cache.get(row.id)
            if vec is None or vec.shape != q_vec.shape:
                continue
            sim = float(np.dot(q_vec, vec))
            if sim >= 0.25:
                scored.append((sim, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            (r.incoming_text.strip(), r.draft_reply.strip())
            for _, r in scored[:top_k]
            if (r.draft_reply or "").strip()
        ]
    except Exception:
        logger.warning("Style retrieval skipped (embedding unavailable); falling back to base prompt.", exc_info=True)
        return []


def get_ig_style_stats() -> Dict[str, Any]:
    """Return how many approved/sent Instagram replies are powering personal style learning."""
    with Session(engine) as session:
        sent_count = len(session.exec(select(PendingIgReply.id).where(PendingIgReply.status == "sent")).all())
    return {
        "status": "ok",
        "approved_examples_in_db": sent_count,
        "cached_embeddings": len(_style_embedding_cache),
        "embedding_model": EMBEDDING_MODEL,
    }


def draft_english_dm_reply(incoming_text: str) -> str:
    """Draft a natural, casual 1-2 sentence English DM reply personalized to your past sent replies."""
    text = (incoming_text or "").strip()
    if not text:
        return "Hey! What's up?"

    try:
        client = _get_client()
        examples = _retrieve_style_examples(text, top_k=3)

        prompt_parts: List[str] = []
        if examples:
            prompt_parts.append("Here are examples of how I actually reply in English (match my exact tone and style):")
            for idx, (ex_in, ex_out) in enumerate(examples, start=1):
                prompt_parts.append(f'{idx}. Incoming: "{ex_in}" -> My reply: "{ex_out}"')
            prompt_parts.append("")

        prompt_parts.append(f"Incoming Instagram DM:\n{text}\n\nWrite my reply:")
        full_prompt = "\n".join(prompt_parts)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[full_prompt],
            config=types.GenerateContentConfig(
                system_instruction=DM_SYSTEM_PROMPT,
                temperature=0.8,
                max_output_tokens=120,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        reply = (response.text or "").strip().replace("\n", " ").strip().strip('"')
        return reply[:500] if reply else "Hey! Sorry, just saw this. What's up?"
    except Exception:
        logger.exception("Failed to draft Instagram DM reply")
        return "Hey! Sorry, just saw this. What's up?"


async def send_instagram_dm(recipient_id: str, text: str) -> Dict[str, Any]:
    """Send an Instagram DM via Meta Graph API."""
    recipient_id = (recipient_id or "").strip()
    text = (text or "").strip()
    if not recipient_id:
        return {"status": "error", "message": "recipient_id is required."}
    if not text:
        return {"status": "error", "message": "text is required."}
    if not IG_ACCESS_TOKEN:
        return {"status": "error", "message": "IG_ACCESS_TOKEN is not set."}

    url = "https://graph.instagram.com/v21.0/me/messages"
    payload = {"recipient": {"id": recipient_id}, "message": {"text": text}}
    headers = {"Authorization": f"Bearer {IG_ACCESS_TOKEN}", "Content-Type": "application/json"}

    try:
        client = await get_http_client()
        resp = await client.post(url, json=payload, headers=headers)
        data = resp.json() if resp.content else {}
        if resp.status_code >= 400:
            return {"status": "error", "message": f"Meta API error ({resp.status_code})", "details": data}
        return {"status": "ok", "message": "DM sent.", "response": data}
    except Exception as exc:
        logger.exception("Failed to send Instagram DM")
        return {"status": "error", "message": str(exc)}
