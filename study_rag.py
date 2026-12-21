from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sqlmodel import Session, select

from database import StudyNote, StudyReview, engine

load_dotenv()

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

_client: genai.Client | None = None
# In-memory cache of normalized embedding vectors keyed by StudyNote.id
_note_embedding_cache: Dict[int, np.ndarray] = {}


def _get_client() -> genai.Client:
    global _client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def _normalize(vec: List[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm == 0:
        return arr
    return arr / norm


def _embed_text(text: str, task_type: str) -> np.ndarray:
    client = _get_client()
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    emb = result.embeddings[0].values
    return _normalize(list(emb))


def _get_note_embedding(note: StudyNote) -> np.ndarray:
    note_id = int(note.id)
    cached = _note_embedding_cache.get(note_id)
    if cached is not None:
        return cached
    text = f"{note.topic}\n\n{note.content_md}"
    vec = _embed_text(text[:8000], task_type="RETRIEVAL_DOCUMENT")
    _note_embedding_cache[note_id] = vec
    return vec


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.dot(a, b))


def search_study_notes(query: str, top_k: int = 3) -> Dict[str, Any]:
    """Semantically search saved study notes by meaning.

    Args:
        query: What to look for (question or topic).
        top_k: Max number of matching notes to return (1-10).
    """
    try:
        q = (query or "").strip()
        if not q:
            return {"status": "error", "message": "query cannot be empty."}
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            top_k = 3
        top_k = max(1, min(top_k, 10))

        with Session(engine) as session:
            notes = session.exec(select(StudyNote).order_by(StudyNote.id.desc())).all()

        if not notes:
            return {"status": "ok", "query": q, "matches": [], "message": "No study notes saved yet."}

        q_vec = _embed_text(q[:4000], task_type="RETRIEVAL_QUERY")
        scored: List[Dict[str, Any]] = []
        for note in notes:
            try:
                n_vec = _get_note_embedding(note)
                score = _cosine(q_vec, n_vec)
            except Exception as e:
                logger.warning("Embedding failed for note %s: %s", note.id, e)
                continue
            if score >= 0.25:
                content = note.content_md or ""
                snippet = content.strip().replace("\n", " ")
                if len(snippet) > 240:
                    snippet = snippet[:237] + "..."
                scored.append(
                    {
                        "id": note.id,
                        "topic": note.topic,
                        "score": round(score, 4),
                        "snippet": snippet,
                        "content_md": content,
                    }
                )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return {"status": "ok", "query": q, "count": len(scored[:top_k]), "matches": scored[:top_k]}
    except Exception as exc:
        logger.exception("search_study_notes failed")
        return {"status": "error", "message": str(exc)}


def _pick_due_note() -> Optional[StudyNote]:
    """Pick most overdue reviewed note, or a note with no review row yet."""
    with Session(engine) as session:
        notes = session.exec(select(StudyNote).order_by(StudyNote.created_at.asc())).all()
        if not notes:
            return None
        reviews = session.exec(select(StudyReview)).all()
        review_by_note = {r.note_id: r for r in reviews}

        # Prefer notes never reviewed (oldest first).
        for note in notes:
            if note.id not in review_by_note:
                return note

        now = datetime.utcnow()
        due_notes: List[tuple[datetime, StudyNote]] = []
        for note in notes:
            rev = review_by_note.get(note.id)
            if rev:
                due_notes.append((rev.next_review_at or now, note))
        if not due_notes:
            return notes[0]
        due_notes.sort(key=lambda x: x[0])  # most overdue first
        return due_notes[0][1]


def generate_quiz_for_note(topic: str | None = None) -> Dict[str, Any]:
    """Generate an active-recall quiz question for a study note.

    Args:
        topic: Optional topic/query. If omitted, picks the most overdue note.
    """
    try:
        note: Optional[StudyNote] = None
        if topic and str(topic).strip():
            result = search_study_notes(str(topic).strip(), top_k=1)
            matches = (result or {}).get("matches") or []
            if not matches:
                return {"status": "error", "message": f"No saved note matched topic '{str(topic).strip()}'."}
            note_id = matches[0]["id"]
            with Session(engine) as session:
                note = session.get(StudyNote, note_id)
        else:
            note = _pick_due_note()

        if not note:
            return {"status": "error", "message": "No study notes found. Save a study note first."}

        client = _get_client()
        prompt = (
            "Create exactly 1 concise exam-style active-recall question from the study note below, "
            "and a short 2-3 sentence model answer. "
            "Use ONLY the note content; do not invent facts.\n\n"
            f"TOPIC: {note.topic}\n\n"
            f"NOTE CONTENT:\n{(note.content_md or '')[:8000]}\n\n"
            "Return in this exact format:\n"
            "QUESTION: <question>\n"
            "ANSWER: <2-3 sentence model answer>"
        )
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.4,
                max_output_tokens=300,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        text = (resp.text or "").strip()
        question = text
        answer = ""
        if "QUESTION:" in text and "ANSWER:" in text:
            after_q = text.split("QUESTION:", 1)[1]
            q_part, a_part = after_q.split("ANSWER:", 1)
            question = q_part.strip() or text
            answer = a_part.strip()
        elif "\n" in text:
            parts = text.split("\n", 1)
            question = parts[0].strip()
            answer = parts[1].strip()

        if not answer:
            answer = "Review the note and answer in your own words."

        return {
            "status": "ok",
            "note_id": note.id,
            "topic": note.topic,
            "question": question,
            "answer": answer,
        }
    except Exception as exc:
        logger.exception("generate_quiz_for_note failed")
        return {"status": "error", "message": str(exc)}


def record_sm2_review(note_id: int, rating: str) -> Dict[str, Any]:
    """Apply SM-2 spaced repetition to a note and schedule next review.

    Args:
        note_id: StudyNote id.
        rating: One of 'again', 'good', 'easy'.
    """
    try:
        if not isinstance(note_id, int) or isinstance(note_id, bool):
            raise ValueError("note_id must be an integer.")
        rating_norm = (rating or "").strip().lower()
        if rating_norm not in {"again", "good", "easy"}:
            raise ValueError("rating must be one of: again, good, easy")

        now = datetime.utcnow()
        with Session(engine) as session:
            note = session.get(StudyNote, note_id)
            if not note:
                return {"status": "error", "message": f"Study note {note_id} not found."}

            review = session.exec(select(StudyReview).where(StudyReview.note_id == note_id)).first()
            if not review:
                review = StudyReview(
                    note_id=note_id,
                    ease_factor=2.5,
                    interval_days=1,
                    repetitions=0,
                    next_review_at=now,
                    last_reviewed_at=None,
                )

            ef = float(review.ease_factor or 2.5)
            reps = int(review.repetitions or 0)
            interval = int(review.interval_days or 1)

            if rating_norm == "again":
                reps = 0
                interval = 1
                ef = max(1.3, ef - 0.2)
            elif rating_norm == "good":
                reps = reps + 1
                if reps == 1:
                    interval = 1
                elif reps == 2:
                    interval = 6
                else:
                    interval = max(1, round(interval * ef))
            elif rating_norm == "easy":
                reps = reps + 1
                ef = ef + 0.15
                interval = max(4, round(interval * ef * 1.3))

            review.ease_factor = round(ef, 4)
            review.repetitions = reps
            review.interval_days = interval
            review.last_reviewed_at = now
            review.next_review_at = now + timedelta(days=interval)

            session.add(review)
            session.commit()
            session.refresh(review)

            return {
                "status": "ok",
                "message": "Review recorded.",
                "note_id": note_id,
                "topic": note.topic,
                "rating": rating_norm,
                "repetitions": review.repetitions,
                "ease_factor": review.ease_factor,
                "interval_days": review.interval_days,
                "next_review_at": review.next_review_at.isoformat(),
            }
    except Exception as exc:
        logger.exception("record_sm2_review failed")
        return {"status": "error", "message": str(exc)}


STUDY_RAG_TOOLS = [search_study_notes]
