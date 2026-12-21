from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from google import genai
from google.genai import types
from sqlmodel import Session, select

from agent import run_agent
from database import AgentTask, DailyLog, engine
from ml_insights import get_ml_productivity_insights
from tools import get_24h_summary

try:
    from google_tools import list_calendar_events, list_recent_emails
except Exception:
    list_calendar_events = None
    list_recent_emails = None

load_dotenv()

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_AUTONOMOUS_STEPS = 6

_planner_client: genai.Client | None = None


def _get_planner_client() -> genai.Client:
    global _planner_client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    if _planner_client is None:
        _planner_client = genai.Client(api_key=GEMINI_API_KEY)
    return _planner_client


def _plan_goal_steps(goal: str, max_steps: int) -> List[str]:
    """Use Gemini to decompose a high-level goal into concrete, safe executable steps."""
    cap = max(1, min(max_steps, MAX_AUTONOMOUS_STEPS))
    prompt = (
        f"Break this personal assistant goal into at most {cap} short, concrete, sequential steps "
        "using only safe internal actions (searching notes/Drive, writing study notes or Google Docs, "
        "logging time, checking/scheduling Calendar, checking ML insights). "
        "NEVER include auto-sending Instagram DMs or external emails.\n"
        'Return ONLY a JSON array of step strings, e.g. ["Step 1...", "Step 2..."].\n\n'
        f"Goal: {goal}"
    )
    try:
        client = _get_planner_client()
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt],
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        raw = (resp.text or "").strip()
        steps = json.loads(raw)
        if isinstance(steps, list):
            cleaned = [str(s).strip() for s in steps if str(s).strip()]
            if cleaned:
                return cleaned[:cap]
    except Exception:
        logger.warning("Goal planner JSON parse failed; falling back to single-step execution.", exc_info=True)
    return [goal]


def run_autonomous_goal(goal: str, max_steps: int = MAX_AUTONOMOUS_STEPS) -> Dict[str, Any]:
    """Plan and autonomously execute a multi-step goal (strictly capped at max_steps=6)."""
    clean_goal = (goal or "").strip()
    if not clean_goal:
        return {"status": "error", "message": "Goal cannot be empty."}

    cap = max(1, min(max_steps, MAX_AUTONOMOUS_STEPS))

    with Session(engine) as session:
        task = AgentTask(goal=clean_goal, status="running", steps_taken=0)
        session.add(task)
        session.commit()
        session.refresh(task)
        task_id = task.id

    step_logs: List[str] = []
    try:
        steps = _plan_goal_steps(clean_goal, cap)
        context_so_far = ""

        for idx, step in enumerate(steps, start=1):
            step_prompt = (
                f"Autonomous goal: {clean_goal}\n"
                f"Current step ({idx}/{len(steps)}): {step}\n"
                + (f"Completed so far:\n{context_so_far}\n" if context_so_far else "")
                + "Execute this step now using your tools and report the concise outcome (include any links created)."
            )
            step_result = run_agent(step_prompt)
            entry = f"{idx}. {step}\n   -> {step_result}"
            step_logs.append(entry)
            context_so_far = "\n".join(step_logs[-3:])

        summary_text = (
            f"🤖 Autonomous Goal #{task_id} Completed ({len(steps)} steps)\n"
            f"Goal: {clean_goal}\n\n" + "\n\n".join(step_logs)
        )

        with Session(engine) as session:
            t = session.get(AgentTask, task_id)
            if t:
                t.status = "done"
                t.steps_taken = len(steps)
                t.result_summary = summary_text[:4000]
                t.completed_at = datetime.utcnow()
                session.add(t)
                session.commit()

        return {
            "status": "ok",
            "task_id": task_id,
            "steps_taken": len(steps),
            "summary": summary_text,
        }
    except Exception as exc:
        logger.exception("Autonomous goal #%s failed", task_id)
        with Session(engine) as session:
            t = session.get(AgentTask, task_id)
            if t:
                t.status = "failed"
                t.steps_taken = len(step_logs)
                t.result_summary = f"Failed: {exc}"
                t.completed_at = datetime.utcnow()
                session.add(t)
                session.commit()
        return {"status": "error", "task_id": task_id, "message": str(exc)}


def build_morning_briefing() -> str:
    """Build the 8:00 AM IST Morning Briefing from Calendar, Gmail, 24h logs, and ML insights."""
    now_ist = datetime.now(IST)
    lines: List[str] = [
        f"☀️ Morning Briefing — {now_ist.strftime('%A, %d %b %Y')}",
        "",
    ]

    # 1. Google Calendar (today / next 24h)
    if list_calendar_events is not None:
        events = list_calendar_events(days_ahead=1)
        if events and not (len(events) == 1 and events[0].get("status") == "error"):
            lines.append("📅 Today's Schedule:")
            for ev in events[:5]:
                start = (ev.get("start") or "")[:16].replace("T", " ")
                lines.append(f"• {start} — {ev.get('title') or '(Untitled)'}")
            lines.append("")
        elif not events:
            lines.append("📅 Today's Schedule: No events booked yet — great day for deep focus.\n")

    # 2. Recent unread Gmail (gracefully skipped if OAuth not connected)
    if list_recent_emails is not None:
        emails = list_recent_emails(limit=3)
        if emails and not (len(emails) == 1 and emails[0].get("status") == "error"):
            lines.append("📧 Recent Inbox:")
            for m in emails[:3]:
                sender = (m.get("from") or "Unknown").split("<")[0].strip()
                subj = m.get("subject") or "(No subject)"
                lines.append(f"• {sender}: {subj}")
            lines.append("")

    # 3. Yesterday's 24h utilization + ML focus guidance
    summary = get_24h_summary()
    if summary.get("status") == "ok":
        lines.append(
            f"⏱️ Last 24h: {summary['total_minutes_logged']} min logged "
            f"({summary['utilization_percent']}% utilization)"
        )

    ml = get_ml_productivity_insights(days=14)
    if ml.get("status") == "ok" and ml.get("has_data"):
        lines.append(
            f"🧠 ML Focus Tip: Your peak window is {ml['peak_focus_window']} "
            f"(7d trend: {ml['trend_7d']}, target today: ~{ml['forecast_tomorrow_minutes']} min)."
        )
        if ml.get("alert"):
            lines.append(f"⚠️ {ml['alert']}")

    lines.append("\nReply with /goal <your main target today> to let me plan and prep it.")
    return "\n".join(lines)


def check_focus_nudge(inactivity_hours: int = 4) -> Optional[str]:
    """Return a gentle Telegram focus nudge if 4+ awake hours passed with no DailyLog entry."""
    now_ist = datetime.now(IST)
    # Quiet hours: 23:00 to 07:30 IST
    if now_ist.hour >= 23 or now_ist.hour < 7 or (now_ist.hour == 7 and now_ist.minute < 30):
        return None

    with Session(engine) as session:
        latest = session.exec(select(DailyLog).order_by(DailyLog.created_at.desc()).limit(1)).first()

    now_utc = datetime.utcnow()
    if latest is None:
        return "⏰ Quick check-in: No sessions logged yet! Send `/log 30 <activity>` or a quick voice note to start your 24h tracker."

    gap = now_utc - latest.created_at
    if gap >= timedelta(hours=inactivity_hours):
        hours = int(gap.total_seconds() // 3600)
        return (
            f"⏰ Focus check-in: It's been {hours}h since your last log ({latest.activity}). "
            "What are you working on right now? Reply with `/log <min> <activity>` or a voice note."
        )
    return None


def list_recent_tasks(limit: int = 5) -> str:
    """Format the most recent autonomous /goal tasks from AgentTask."""
    with Session(engine) as session:
        rows = session.exec(select(AgentTask).order_by(AgentTask.created_at.desc()).limit(limit)).all()
    if not rows:
        return "No autonomous goals run yet. Try `/goal Prepare short study notes on OS Deadlocks`."
    lines = ["🤖 Recent Autonomous Goals:"]
    for r in rows:
        icon = {"done": "✅", "running": "⏳", "failed": "❌"}.get(r.status, "•")
        lines.append(f"{icon} #{r.id} [{r.status}, {r.steps_taken} steps] — {r.goal}")
    return "\n".join(lines)
