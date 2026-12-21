from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict

from sqlmodel import Session, select

from database import DailyLog, StudyNote, engine

NOTES_DIR = Path(__file__).resolve().parent / "notes"
NOTES_DIR.mkdir(parents=True, exist_ok=True)


def _clean_text(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty.")
    return cleaned


def _validate_minutes(minutes: int) -> int:
    if not isinstance(minutes, int) or isinstance(minutes, bool):
        raise ValueError("minutes must be an integer.")
    if minutes <= 0:
        raise ValueError("minutes must be greater than 0.")
    return minutes


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:60] or "note"


def log_daily_activity(activity: str, category: str, minutes: int) -> Dict[str, Any]:
    """Save a timed activity to the DailyLog table for the 24-hour progress tracker.

    Args:
        activity: What you did (e.g., "Studied DSA arrays").
        category: Category label (e.g., "study", "work", "health", "personal").
        minutes: Duration in minutes (must be > 0).
    """
    try:
        activity_clean = _clean_text(activity, "activity")
        category_clean = _clean_text(category, "category").lower()
        minutes_val = _validate_minutes(minutes)

        entry = DailyLog(activity=activity_clean, category=category_clean, minutes=minutes_val)
        with Session(engine) as session:
            session.add(entry)
            session.commit()
            session.refresh(entry)

        return {
            "status": "ok",
            "message": "Activity logged.",
            "entry": {
                "id": entry.id,
                "activity": entry.activity,
                "category": entry.category,
                "minutes": entry.minutes,
                "created_at": entry.created_at.isoformat(),
            },
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def get_24h_summary() -> Dict[str, Any]:
    """Get a summary of the last 24 hours from DailyLog.

    Returns total minutes per category, percent utilization out of 1440 minutes,
    and unlogged minutes.
    """
    try:
        since = datetime.utcnow() - timedelta(hours=24)
        with Session(engine) as session:
            rows = session.exec(select(DailyLog).where(DailyLog.created_at >= since)).all()

        totals: Dict[str, int] = {}
        for row in rows:
            totals[row.category] = totals.get(row.category, 0) + row.minutes

        total_minutes = sum(totals.values())
        day_minutes = 24 * 60
        utilization_percent = round((total_minutes / day_minutes) * 100, 2)
        unlogged_minutes = max(day_minutes - total_minutes, 0)

        # Sort categories by minutes desc for readability.
        totals_sorted = dict(sorted(totals.items(), key=lambda kv: kv[1], reverse=True))

        return {
            "status": "ok",
            "window_hours": 24,
            "since_utc": since.isoformat(),
            "total_minutes_logged": total_minutes,
            "day_minutes": day_minutes,
            "utilization_percent": utilization_percent,
            "unlogged_minutes": unlogged_minutes,
            "totals_by_category": totals_sorted,
            "entry_count": len(rows),
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def save_study_note(topic: str, content_md: str) -> Dict[str, Any]:
    """Save a structured study note to the database and as a Markdown file.

    Args:
        topic: The subject/title of the note.
        content_md: The note content in Markdown format.
    """
    try:
        topic_clean = _clean_text(topic, "topic")
        content_clean = _clean_text(content_md, "content_md")

        note = StudyNote(topic=topic_clean, content_md=content_clean)
        with Session(engine) as session:
            session.add(note)
            session.commit()
            session.refresh(note)

        timestamp = (note.created_at or datetime.utcnow()).strftime("%Y%m%d-%H%M%S")
        filename = f"{timestamp}_{_slugify(topic_clean)}.md"
        file_path = NOTES_DIR / filename

        md_body = f"# {topic_clean}\n\n"
        md_body += f"_Saved: {(note.created_at or datetime.utcnow()).isoformat()} UTC_\n\n"
        md_body += content_clean.rstrip() + "\n"
        file_path.write_text(md_body, encoding="utf-8")

        return {
            "status": "ok",
            "message": "Study note saved.",
            "note": {
                "id": note.id,
                "topic": note.topic,
                "created_at": note.created_at.isoformat(),
                "file_path": str(file_path),
            },
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def format_instagram_reply(sender: str, reply_text: str) -> Dict[str, Any]:
    """Format a drafted Instagram reply for sending.

    The main agent should craft the natural, human-like English reply text and
    pass it here. This tool validates and packages the reply (no LLM call).

    Args:
        sender: The Instagram sender's name/handle.
        reply_text: The drafted reply text (natural, casual, 1-2 sentences).
    """
    try:
        sender_clean = _clean_text(sender, "sender")
        reply_clean = _clean_text(reply_text, "reply_text")

        # Light sanity check: keep replies concise.
        if len(reply_clean) > 500:
            raise ValueError("reply_text is too long (max 500 characters).")

        return {
            "status": "ok",
            "platform": "instagram",
            "sender": sender_clean,
            "reply_text": reply_clean,
            "char_count": len(reply_clean),
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


# Tool registry for the agent (function declarations are derived automatically).
TOOL_FUNCTIONS = [
    log_daily_activity,
    get_24h_summary,
    save_study_note,
    format_instagram_reply,
]
