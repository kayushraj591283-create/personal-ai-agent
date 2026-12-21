from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sqlmodel import Session, select

from database import DailyLog, engine

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")

KNOWN_CATEGORIES = {
    "study",
    "coding",
    "work",
    "health",
    "personal",
    "break",
    "sleep",
    "college",
    "project",
}

# Cold-start seed examples so auto-classification works accurately from Day 1
# and adapts automatically as your own DailyLog history grows.
_SEED_TRAINING_DATA: List[Tuple[str, str]] = [
    ("studied dsa arrays and linked lists", "study"),
    ("revised operating systems deadlocks and paging", "study"),
    ("read dbms normalization notes for exam", "study"),
    ("practiced engineering mathematics integration problems", "study"),
    ("prepared for aktu semester exam and viva", "study"),
    ("watched lecture on computer networks osi model", "study"),
    ("built fastapi backend endpoint in python", "coding"),
    ("fixed react frontend bug and pushed to github", "coding"),
    ("solved 3 leetcode graph problems", "coding"),
    ("deployed personal ai agent on render postgres", "coding"),
    ("wrote sqlmodel database migration script", "coding"),
    ("worked on instagram clone socketio chat", "coding"),
    ("gym workout and pushups", "health"),
    ("morning run and stretching exercise", "health"),
    ("ate lunch and drank water", "health"),
    ("meditation and evening walk", "health"),
    ("replied to emails and updated resume", "work"),
    ("attended college lab and classes", "college"),
    ("submitted assignment on portal", "college"),
    ("scrolled instagram reels and youtube shorts", "break"),
    ("watched movie and chilled with friends", "break"),
    ("power nap and night sleep", "sleep"),
    ("talked to family and cleaned room", "personal"),
]

_clf_cache: Pipeline | None = None
_clf_user_log_count: int = -1


def _get_or_train_classifier() -> Tuple[Pipeline, int]:
    """Train (or reuse cached) TF-IDF + LogisticRegression classifier on seed + user DailyLog rows."""
    global _clf_cache, _clf_user_log_count

    with Session(engine) as session:
        user_rows = session.exec(select(DailyLog.activity, DailyLog.category)).all()

    user_count = len(user_rows)
    if _clf_cache is not None and user_count == _clf_user_log_count:
        return _clf_cache, user_count

    texts: List[str] = [t for t, _ in _SEED_TRAINING_DATA]
    labels: List[str] = [c for _, c in _SEED_TRAINING_DATA]

    # Weight user's own logs 2x so the model adapts quickly to personal phrasing.
    for activity, category in user_rows:
        act = (activity or "").strip().lower()
        cat = (category or "").strip().lower()
        if act and cat:
            texts.extend([act, act])
            labels.extend([cat, cat])

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", LogisticRegression(max_iter=300)),
        ]
    )
    pipeline.fit(texts, labels)

    _clf_cache = pipeline
    _clf_user_log_count = user_count
    return pipeline, user_count


def predict_activity_category(activity: str) -> Dict[str, Any]:
    """Predict the best category for an activity description using scikit-learn (local, ~2 ms).

    Args:
        activity: Plain text description of what you did (e.g., "solved 3 binary tree problems").
    """
    try:
        cleaned = (activity or "").strip()
        if not cleaned:
            raise ValueError("activity cannot be empty.")

        model, user_count = _get_or_train_classifier()
        probs = model.predict_proba([cleaned.lower()])[0]
        best_idx = int(np.argmax(probs))
        predicted_category = str(model.classes_[best_idx])
        confidence = round(float(probs[best_idx]) * 100, 1)

        return {
            "status": "ok",
            "activity": cleaned,
            "category": predicted_category,
            "confidence_percent": confidence,
            "trained_on_user_logs": user_count,
        }
    except Exception as exc:
        logger.exception("Auto-classification error")
        return {"status": "error", "message": str(exc)}


def _to_ist(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST)


def _hour_block_label(hour: int) -> str:
    start = (hour // 3) * 3
    end = (start + 3) % 24
    return f"{start:02d}:00-{end:02d}:00 IST"


def get_ml_productivity_insights(days: int = 14) -> Dict[str, Any]:
    """Run scikit-learn peak-hour analysis, 7-day trend forecasting, and dip detection on DailyLog.

    Args:
        days: Lookback window in days (between 3 and 90, default 14).
    """
    try:
        if not isinstance(days, int) or isinstance(days, bool):
            raise ValueError("days must be an integer.")
        days = max(3, min(days, 90))

        now_utc = datetime.utcnow()
        since_utc = now_utc - timedelta(days=days)
        with Session(engine) as session:
            rows = session.exec(select(DailyLog).where(DailyLog.created_at >= since_utc)).all()

        if not rows:
            return {
                "status": "ok",
                "has_data": False,
                "message": "No activities logged yet. Log a few sessions with /log to unlock ML insights.",
            }

        # 1. Peak-hour analysis (3-hour IST blocks) & category totals
        block_minutes: Dict[str, int] = {}
        category_minutes: Dict[str, int] = {}
        daily_totals: Dict[str, int] = {}

        today_ist = _to_ist(now_utc).date()
        for row in rows:
            ist_dt = _to_ist(row.created_at)
            block = _hour_block_label(ist_dt.hour)
            block_minutes[block] = block_minutes.get(block, 0) + row.minutes
            category_minutes[row.category] = category_minutes.get(row.category, 0) + row.minutes
            day_key = ist_dt.date().isoformat()
            daily_totals[day_key] = daily_totals.get(day_key, 0) + row.minutes

        peak_block, peak_block_mins = max(block_minutes.items(), key=lambda kv: kv[1])
        total_mins = sum(category_minutes.values())
        top_categories = dict(sorted(category_minutes.items(), key=lambda kv: kv[1], reverse=True)[:4])

        # 2. 7-day LinearRegression trend & tomorrow's forecast
        last_7_dates = [(today_ist - timedelta(days=i)).isoformat() for i in range(6, -1, -1)]
        y_vals = np.array([daily_totals.get(d, 0) for d in last_7_dates], dtype=float)
        x_vals = np.arange(len(last_7_dates), dtype=float).reshape(-1, 1)

        reg = LinearRegression()
        reg.fit(x_vals, y_vals)
        slope_per_day = round(float(reg.coef_[0]), 1)
        tomorrow_pred = max(0, int(round(float(reg.predict([[7.0]])[0]))))
        avg_7d = round(float(np.mean(y_vals)), 1)

        if slope_per_day >= 5.0:
            trend = "improving"
        elif slope_per_day <= -5.0:
            trend = "declining"
        else:
            trend = "steady"

        # 3. Last-24h dip / anomaly alert against 7-day rolling mean
        since_24h = now_utc - timedelta(hours=24)
        last_24h_mins = sum(r.minutes for r in rows if r.created_at >= since_24h)
        alert = None
        if avg_7d >= 30 and last_24h_mins < avg_7d * 0.7:
            drop_pct = round((1 - (last_24h_mins / avg_7d)) * 100)
            alert = f"Output dipped {drop_pct}% below your 7-day average ({last_24h_mins} min vs {avg_7d:.0f} min/day)."

        return {
            "status": "ok",
            "has_data": True,
            "window_days": days,
            "entry_count": len(rows),
            "total_minutes": total_mins,
            "last_24h_minutes": last_24h_mins,
            "avg_daily_7d_minutes": avg_7d,
            "peak_focus_window": peak_block,
            "peak_window_minutes": peak_block_mins,
            "trend_7d": trend,
            "slope_minutes_per_day": slope_per_day,
            "forecast_tomorrow_minutes": tomorrow_pred,
            "top_categories": top_categories,
            "alert": alert,
        }
    except Exception as exc:
        logger.exception("ML insights error")
        return {"status": "error", "message": str(exc)}


def format_ml_insights(data: Dict[str, Any]) -> str:
    """Format ML productivity insights cleanly for Telegram."""
    if data.get("status") != "ok":
        return f"ML insights error: {data.get('message')}"
    if not data.get("has_data"):
        return data.get("message", "No data yet.")

    slope = data["slope_minutes_per_day"]
    slope_str = f"+{slope}" if slope >= 0 else f"{slope}"
    lines = [
        f"🧠 ML Productivity Insights (last {data['window_days']}d)",
        f"• Peak window: {data['peak_focus_window']} ({data['peak_window_minutes']} min)",
        f"• 7-day average: {data['avg_daily_7d_minutes']} min/day",
        f"• 7-day trend: {data['trend_7d']} ({slope_str} min/day)",
        f"• Tomorrow forecast: ~{data['forecast_tomorrow_minutes']} min",
        f"• Last 24h logged: {data['last_24h_minutes']} min",
        "",
        "Top categories:",
    ]
    for cat, mins in (data.get("top_categories") or {}).items():
        lines.append(f"- {cat}: {mins} min")

    if data.get("alert"):
        lines.extend(["", f"⚠️ {data['alert']}"])

    return "\n".join(lines)


ML_TOOL_FUNCTIONS = [predict_activity_category, get_ml_productivity_insights]
