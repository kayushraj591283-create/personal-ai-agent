from __future__ import annotations

import asyncio
import hmac
import io
import json
import logging
import os
from contextlib import asynccontextmanager, suppress
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sqlmodel import Session
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent import get_active_provider, run_agent, run_agent_audio, set_active_provider
from autonomous import (
    build_morning_briefing,
    check_focus_nudge,
    list_recent_tasks,
    run_autonomous_goal,
)
from database import PendingIgReply, create_db_and_tables, engine
from instagram_service import close_http_client, draft_english_dm_reply, send_instagram_dm, verify_meta_signature
from ml_insights import (
    KNOWN_CATEGORIES,
    format_ml_insights,
    get_ml_productivity_insights,
    predict_activity_category,
)
from study_rag import generate_quiz_for_note, record_sm2_review, search_study_notes
from tools import get_24h_summary, log_daily_activity

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_TELEGRAM_CHAT_ID = os.getenv("ALLOWED_TELEGRAM_CHAT_ID")
IG_VERIFY_TOKEN = os.getenv("IG_VERIFY_TOKEN", "")
IG_AUTO_REPLY = os.getenv("IG_AUTO_REPLY", "false").strip().lower() == "true"
PUBLIC_BASE_URL = (os.getenv("PUBLIC_BASE_URL") or "").strip().rstrip("/")
TELEGRAM_WEBHOOK_SECRET = (os.getenv("TELEGRAM_WEBHOOK_SECRET") or "").strip()
TELEGRAM_WEBHOOK_PATH = "/webhook/telegram"
APP_PIN = (os.getenv("APP_PIN") or "").strip()
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def require_app_pin(x_app_pin: Optional[str] = Header(default=None)) -> None:
    """Optional PIN guard for UI/API endpoints. Skipped when APP_PIN is empty (dev)."""
    if not APP_PIN:
        return
    if not x_app_pin or not hmac.compare_digest(x_app_pin.strip(), APP_PIN):
        raise HTTPException(status_code=401, detail="Invalid or missing app PIN.")

telegram_app: Optional[Application] = None
scheduler: Optional[AsyncIOScheduler] = None

# In-memory quiz answer cache (note_id -> {question, answer, topic})
_quiz_cache: Dict[int, Dict[str, str]] = {}


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Your command or message for the agent.")


class ChatResponse(BaseModel):
    reply: str


def _is_allowed_chat(chat_id: Optional[int]) -> bool:
    if not ALLOWED_TELEGRAM_CHAT_ID:
        logger.warning("ALLOWED_TELEGRAM_CHAT_ID is not set; rejecting all Telegram messages.")
        return False
    try:
        allowed = int(ALLOWED_TELEGRAM_CHAT_ID.strip())
    except ValueError:
        logger.error("ALLOWED_TELEGRAM_CHAT_ID is not a valid integer.")
        return False
    return chat_id == allowed


def _allowed_chat_id_int() -> Optional[int]:
    try:
        return int((ALLOWED_TELEGRAM_CHAT_ID or "").strip())
    except ValueError:
        return None


def _ig_keyboard(pending_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[
            InlineKeyboardButton("Send", callback_data=f"ig_send:{pending_id}"),
            InlineKeyboardButton("Redraft", callback_data=f"ig_redraft:{pending_id}"),
            InlineKeyboardButton("Ignore", callback_data=f"ig_ignore:{pending_id}"),
        ]]
    )


def _format_pending_preview(sender_id: str, incoming_text: str, draft_reply: str, pending_id: int, status: str = "pending") -> str:
    return (
        f"Instagram DM (pending #{pending_id}, {status})\n"
        f"From: {sender_id}\n\n"
        f"Incoming:\n{incoming_text}\n\n"
        f"Draft reply:\n{draft_reply}"
    )


def _format_daily_report(summary: Dict[str, Any]) -> str:
    if summary.get("status") != "ok":
        return f"Daily report error: {summary.get('message')}"
    lines = [
        "📊 Daily 24-hour Progress Report",
        f"Logged: {summary['total_minutes_logged']} / {summary['day_minutes']} min ({summary['utilization_percent']}%)",
        f"Unlogged: {summary['unlogged_minutes']} min",
        f"Entries: {summary['entry_count']}",
        "",
        "By category:",
    ]
    totals = summary.get("totals_by_category") or {}
    if totals:
        for cat, mins in totals.items():
            lines.append(f"- {cat}: {mins} min")
    else:
        lines.append("- (no activity logged in the last 24h)")
    return "\n".join(lines)


async def _send_text(chat_id: int, text: str) -> None:
    if not telegram_app:
        return
    max_len = 4096
    for i in range(0, len(text), max_len):
        await telegram_app.bot.send_message(chat_id=chat_id, text=text[i : i + max_len])


# -------------------------
# Telegram handlers
# -------------------------

async def handle_telegram_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    chat = update.effective_chat
    if not message or not chat or not _is_allowed_chat(chat.id):
        return

    user_text = (message.text or "").strip()
    if not user_text:
        await message.reply_text("Please send a text message.")
        return

    await context.bot.send_chat_action(chat_id=chat.id, action="typing")
    reply = await asyncio.to_thread(run_agent, user_text)

    max_len = 4096
    for i in range(0, len(reply), max_len):
        await message.reply_text(reply[i : i + max_len])


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    chat = update.effective_chat
    if not message or not chat or not _is_allowed_chat(chat.id):
        return

    voice = message.voice
    if not voice:
        await message.reply_text("No voice audio found.")
        return

    duration = int(voice.duration or 0)
    file_size = int(voice.file_size or 0)
    if duration > 120:
        await message.reply_text("That voice note is a bit long. Please keep it under 120 seconds.")
        return
    if file_size > 10 * 1024 * 1024:
        await message.reply_text("That voice note is too large (over 10 MB). Please send a shorter one.")
        return

    await context.bot.send_chat_action(chat_id=chat.id, action="typing")
    try:
        buf = io.BytesIO()
        tg_file = await voice.get_file()
        await tg_file.download_to_memory(out=buf)
        audio_bytes = buf.getvalue()
        reply = await asyncio.to_thread(run_agent_audio, audio_bytes, "audio/ogg")
    except Exception as exc:
        logger.exception("Voice handling failed")
        reply = f"Sorry, I couldn't process that voice note: {exc}"

    max_len = 4096
    for i in range(0, len(reply), max_len):
        await message.reply_text(reply[i : i + max_len])


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    await msg.reply_text(
        "Personal AI agent is online.\n"
        "Commands: /goal <big task>, /brief, /tasks, /24h, /insights, /notes <query>, /quiz [topic], /log <min> [category] <activity>, /model <gemini|groq|openrouter>, /igreply <id> <text>\n"
        "You can also send text or voice commands."
    )


async def goal_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Autonomous multi-step goal planner & executor (max 6 steps)."""
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    goal_text = " ".join(context.args or []).strip()
    if not goal_text:
        await msg.reply_text("Usage: /goal <high-level goal>\nExample: /goal Prepare DBMS Normalization notes and save to Google Docs")
        return
    await msg.reply_text(f"🤖 Planning & executing goal (max 6 steps)...\nGoal: {goal_text}")
    await context.bot.send_chat_action(chat_id=chat.id, action="typing")
    result = await asyncio.to_thread(run_autonomous_goal, goal_text, 6)
    text = result.get("summary") if result.get("status") == "ok" else f"❌ Goal failed: {result.get('message')}"
    max_len = 4096
    for i in range(0, len(text), max_len):
        await msg.reply_text(text[i : i + max_len])


async def notes_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Semantic search over saved study notes (RAG)."""
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    query = " ".join(context.args or []).strip()
    if not query:
        await msg.reply_text("Usage: /notes <query>\nExample: /notes binary search time complexity")
        return
    await context.bot.send_chat_action(chat_id=chat.id, action="typing")
    result = await asyncio.to_thread(search_study_notes, query, 3)
    if result.get("status") != "ok":
        await msg.reply_text(f"Notes search failed: {result.get('message')}")
        return
    matches = result.get("matches") or []
    if not matches:
        await msg.reply_text(f"No matching notes found for: {query}")
        return
    lines = [f"Notes matching: {query}"]
    for m in matches:
        lines.append(f"\n#{m.get('id')} [{m.get('score')}] {m.get('topic')}\n{m.get('snippet')}")
    await msg.reply_text("\n".join(lines)[:4000])


async def quiz_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate an active-recall quiz question from a study note."""
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    topic = " ".join(context.args or []).strip() or None
    await context.bot.send_chat_action(chat_id=chat.id, action="typing")
    result = await asyncio.to_thread(generate_quiz_for_note, topic)
    if result.get("status") != "ok":
        await msg.reply_text(f"Quiz error: {result.get('message')}")
        return
    note_id = int(result["note_id"])
    _quiz_cache[note_id] = {
        "topic": result.get("topic", ""),
        "question": result.get("question", ""),
        "answer": result.get("answer", ""),
    }
    text = f"Quiz ({result.get('topic')})\n\nQ: {result.get('question')}"
    keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("Show Answer", callback_data=f"quiz_ans:{note_id}")]])
    await msg.reply_text(text[:4000], reply_markup=keyboard)


async def brief_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Trigger the Morning Briefing on demand."""
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    await context.bot.send_chat_action(chat_id=chat.id, action="typing")
    briefing = await asyncio.to_thread(build_morning_briefing)
    await msg.reply_text(briefing)


async def tasks_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show recent autonomous /goal runs."""
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    text = await asyncio.to_thread(list_recent_tasks, 5)
    await msg.reply_text(text)


async def summary_24h_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fast-path: no Gemini, direct DB summary."""
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    summary = await asyncio.to_thread(get_24h_summary)
    await msg.reply_text(_format_daily_report(summary))


async def insights_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fast-path: scikit-learn peak-hour analysis, 7-day trend & tomorrow forecast."""
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    data = await asyncio.to_thread(get_ml_productivity_insights, 14)
    await msg.reply_text(format_ml_insights(data))


async def log_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fast-path with ML auto-classification: /log <minutes> [category] <activity...>"""
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return

    args = context.args or []
    if len(args) < 2:
        await msg.reply_text(
            "Usage: /log <minutes> [category] <activity>\n"
            "Examples:\n• /log 45 solved 3 graph problems (auto-tagged by ML)\n"
            "• /log 45 study DSA arrays"
        )
        return
    try:
        minutes = int(args[0])
    except ValueError:
        await msg.reply_text("Minutes must be a whole number. Example: /log 45 solved 3 graph problems")
        return

    auto_note = ""
    if len(args) >= 3 and args[1].lower() in KNOWN_CATEGORIES:
        category = args[1].lower()
        activity = " ".join(args[2:]).strip()
    else:
        activity = " ".join(args[1:]).strip()
        pred = await asyncio.to_thread(predict_activity_category, activity)
        if pred.get("status") == "ok":
            category = pred["category"]
            auto_note = f" · ML {pred['confidence_percent']}%"
        else:
            category = "personal"

    result = await asyncio.to_thread(log_daily_activity, activity, category, minutes)
    if result.get("status") == "ok":
        entry = result.get("entry", {})
        await msg.reply_text(
            f"✅ Logged {entry.get('minutes')} min [{entry.get('category')}{auto_note}] — {entry.get('activity')}"
        )
    else:
        await msg.reply_text(f"❌ Could not log activity: {result.get('message')}")


async def model_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return
    args = context.args or []
    if not args:
        await msg.reply_text(f"Current LLM provider: {get_active_provider()}\nUsage: /model <gemini|groq|openrouter|ollama>")
        return
    try:
        provider = set_active_provider(args[0])
        await msg.reply_text(f"✅ Active LLM provider set to: {provider}")
    except Exception as exc:
        await msg.reply_text(f"❌ {exc}")


async def igreply_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat = update.effective_chat
    msg = update.effective_message
    if not chat or not msg or not _is_allowed_chat(chat.id):
        return

    args = context.args or []
    if len(args) < 2:
        await msg.reply_text("Usage: /igreply <pending_id> <custom reply text>")
        return
    try:
        pending_id = int(args[0])
    except ValueError:
        await msg.reply_text("pending_id must be a number.")
        return

    custom_text = " ".join(args[1:]).strip()
    if not custom_text:
        await msg.reply_text("Reply text cannot be empty.")
        return

    with Session(engine) as session:
        pending = session.get(PendingIgReply, pending_id)
        if not pending:
            await msg.reply_text(f"No pending Instagram reply found for id {pending_id}.")
            return
        if pending.status != "pending":
            await msg.reply_text(f"Pending reply #{pending_id} is already {pending.status}.")
            return
        sender_id = pending.sender_id

    result = await send_instagram_dm(sender_id, custom_text)
    if result.get("status") != "ok":
        await msg.reply_text(f"Failed to send: {result.get('message')}")
        return

    with Session(engine) as session:
        pending = session.get(PendingIgReply, pending_id)
        if pending:
            pending.status = "sent"
            pending.draft_reply = custom_text
            session.add(pending)
            session.commit()

    await msg.reply_text(f"✅ Sent custom reply for Instagram pending #{pending_id}.")


async def handle_ig_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query:
        return
    chat = update.effective_chat
    if not chat or not _is_allowed_chat(chat.id):
        await query.answer("Not authorized.", show_alert=True)
        return

    data = (query.data or "").strip()

    # Quiz callbacks
    if data.startswith("quiz_ans:"):
        try:
            note_id = int(data.split(":", 1)[1])
        except ValueError:
            await query.answer("Invalid quiz id.")
            return
        cached = _quiz_cache.get(note_id)
        if not cached:
            await query.answer("Quiz expired. Run /quiz again.", show_alert=True)
            return
        answer = cached.get("answer", "")
        topic = cached.get("topic", "")
        question = cached.get("question", "")
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("Again (1d)", callback_data=f"quiz_rate:{note_id}:again"),
            InlineKeyboardButton("Good", callback_data=f"quiz_rate:{note_id}:good"),
            InlineKeyboardButton("Easy", callback_data=f"quiz_rate:{note_id}:easy"),
        ]])
        await query.edit_message_text(
            f"Quiz ({topic})\n\nQ: {question}\n\nA: {answer}\n\nRate your recall:",
            reply_markup=keyboard,
        )
        await query.answer()
        return

    if data.startswith("quiz_rate:"):
        parts = data.split(":")
        if len(parts) != 3:
            await query.answer("Invalid rating action.")
            return
        try:
            note_id = int(parts[1])
        except ValueError:
            await query.answer("Invalid quiz id.")
            return
        rating = parts[2]
        result = await asyncio.to_thread(record_sm2_review, note_id, rating)
        if result.get("status") != "ok":
            await query.answer("Failed to save review.", show_alert=True)
            return
        cached = _quiz_cache.get(note_id, {})
        topic = result.get("topic") or cached.get("topic", "")
        question = cached.get("question", "")
        answer = cached.get("answer", "")
        next_review = (result.get("next_review_at") or "")[:10]
        await query.edit_message_text(
            f"Quiz ({topic})\n\nQ: {question}\n\nA: {answer}\n\n"
            f"Rated: {rating}. Next review: {next_review} (interval {result.get('interval_days')}d)."
        )
        await query.answer("Saved")
        return
    if ":" not in data:
        await query.answer("Invalid action.")
        return
    action, id_str = data.split(":", 1)
    try:
        pending_id = int(id_str)
    except ValueError:
        await query.answer("Invalid id.")
        return

    with Session(engine) as session:
        pending = session.get(PendingIgReply, pending_id)
        if not pending:
            await query.answer("Not found.", show_alert=True)
            return
        if pending.status != "pending" and action in {"ig_send", "ig_redraft", "ig_ignore"}:
            await query.answer(f"Already {pending.status}.", show_alert=True)
            return
        sender_id = pending.sender_id
        incoming_text = pending.incoming_text
        draft_reply = pending.draft_reply

    if action == "ig_send":
        await query.answer("Sending...")
        result = await send_instagram_dm(sender_id, draft_reply)
        if result.get("status") != "ok":
            await query.edit_message_text(_format_pending_preview(sender_id, incoming_text, draft_reply, pending_id, "send_failed") + f"\n\nError: {result.get('message')}")
            return
        with Session(engine) as session:
            p = session.get(PendingIgReply, pending_id)
            if p:
                p.status = "sent"
                session.add(p)
                session.commit()
        await query.edit_message_text(_format_pending_preview(sender_id, incoming_text, draft_reply, pending_id, "sent") + "\n\n✅ Sent to Instagram.")
        return

    if action == "ig_redraft":
        await query.answer("Redrafting...")
        new_draft = await asyncio.to_thread(draft_english_dm_reply, incoming_text)
        with Session(engine) as session:
            p = session.get(PendingIgReply, pending_id)
            if p:
                p.draft_reply = new_draft
                session.add(p)
                session.commit()
        await query.edit_message_text(_format_pending_preview(sender_id, incoming_text, new_draft, pending_id, "pending"), reply_markup=_ig_keyboard(pending_id))
        return

    if action == "ig_ignore":
        await query.answer("Ignored.")
        with Session(engine) as session:
            p = session.get(PendingIgReply, pending_id)
            if p:
                p.status = "ignored"
                session.add(p)
                session.commit()
        await query.edit_message_text(_format_pending_preview(sender_id, incoming_text, draft_reply, pending_id, "ignored") + "\n\n🚫 Ignored.")
        return

    await query.answer("Unknown action.")


# -------------------------
# Telegram app setup
# -------------------------

def _build_telegram_application() -> Application:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set.")
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    application.add_handler(CommandHandler("start", start_cmd))
    application.add_handler(CommandHandler("goal", goal_cmd))
    application.add_handler(CommandHandler("brief", brief_cmd))
    application.add_handler(CommandHandler("tasks", tasks_cmd))
    application.add_handler(CommandHandler("notes", notes_cmd))
    application.add_handler(CommandHandler("quiz", quiz_cmd))
    application.add_handler(CommandHandler("24h", summary_24h_cmd))
    application.add_handler(CommandHandler("insights", insights_cmd))
    application.add_handler(CommandHandler("log", log_cmd))
    application.add_handler(CommandHandler("model", model_cmd))
    application.add_handler(CommandHandler("igreply", igreply_cmd))
    application.add_handler(CallbackQueryHandler(handle_ig_callback, pattern=r"^(ig_(send|redraft|ignore)|quiz_(ans|rate)):"))
    application.add_handler(MessageHandler(filters.VOICE, handle_voice))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_telegram_message))
    return application


async def start_telegram_polling() -> Optional[Application]:
    if not TELEGRAM_BOT_TOKEN:
        logger.info("TELEGRAM_BOT_TOKEN not set; Telegram bot polling is disabled.")
        return None
    if not ALLOWED_TELEGRAM_CHAT_ID:
        logger.warning("ALLOWED_TELEGRAM_CHAT_ID not set; Telegram bot will reject all messages.")

    application = _build_telegram_application()
    logger.info("Starting Telegram bot polling...")
    await application.initialize()
    await application.start()
    await application.updater.start_polling(allowed_updates=Update.ALL_TYPES)
    logger.info("Telegram bot polling started (restricted to chat_id=%s).", ALLOWED_TELEGRAM_CHAT_ID)
    return application


async def stop_telegram_polling(application: Optional[Application]) -> None:
    if not application:
        return
    logger.info("Stopping Telegram bot...")
    with suppress(Exception):
        if application.updater and application.updater.running:
            await application.updater.stop()
    with suppress(Exception):
        if application.running:
            await application.stop()
    with suppress(Exception):
        await application.shutdown()
    logger.info("Telegram bot stopped.")


# -------------------------
# Scheduled report
# -------------------------

async def send_daily_progress_report() -> None:
    chat_id = _allowed_chat_id_int()
    if not chat_id or not telegram_app:
        logger.warning("Skipping daily report: Telegram/chat_id not configured.")
        return
    summary = await asyncio.to_thread(get_24h_summary)
    report = _format_daily_report(summary)
    try:
        await telegram_app.bot.send_message(chat_id=chat_id, text=report)
        logger.info("Daily progress report sent to chat_id=%s", chat_id)
    except Exception:
        logger.exception("Failed to send daily progress report")


async def send_morning_briefing() -> None:
    chat_id = _allowed_chat_id_int()
    if not chat_id or not telegram_app:
        return
    try:
        briefing = await asyncio.to_thread(build_morning_briefing)
        await telegram_app.bot.send_message(chat_id=chat_id, text=briefing)
        logger.info("Morning briefing sent to chat_id=%s", chat_id)
    except Exception:
        logger.exception("Failed to send morning briefing")


async def send_smart_focus_nudge() -> None:
    chat_id = _allowed_chat_id_int()
    if not chat_id or not telegram_app:
        return
    try:
        nudge = await asyncio.to_thread(check_focus_nudge, 4)
        if nudge:
            await telegram_app.bot.send_message(chat_id=chat_id, text=nudge)
            logger.info("Focus nudge sent to chat_id=%s", chat_id)
    except Exception:
        logger.exception("Failed to send focus nudge")


async def start_scheduler() -> Optional[AsyncIOScheduler]:
    ist = ZoneInfo("Asia/Kolkata")
    sched = AsyncIOScheduler(timezone=ist)
    sched.add_job(
        send_morning_briefing,
        CronTrigger(hour=8, minute=0, timezone=ist),
        id="morning_briefing",
        replace_existing=True,
    )
    sched.add_job(
        send_smart_focus_nudge,
        CronTrigger(hour="10,14,18,21", minute=0, timezone=ist),
        id="smart_focus_nudge",
        replace_existing=True,
    )
    sched.add_job(
        send_daily_progress_report,
        CronTrigger(hour=22, minute=30, timezone=ist),
        id="daily_progress_report",
        replace_existing=True,
    )
    sched.start()
    logger.info("Scheduler started (08:00 brief, 4h daytime focus nudges, 22:30 nightly report IST).")
    return sched


def _verify_telegram_webhook_secret(secret_header: Optional[str]) -> bool:
    if not TELEGRAM_WEBHOOK_SECRET:
        return True
    return hmac.compare_digest(secret_header or "", TELEGRAM_WEBHOOK_SECRET)


# -------------------------
# Background task workers
# -------------------------

async def _process_telegram_update(payload: Dict[str, Any]) -> None:
    if not telegram_app:
        return
    try:
        update = Update.de_json(payload, telegram_app.bot)
        await telegram_app.process_update(update)
    except Exception:
        logger.exception("Failed to process Telegram update in background")


async def _process_instagram_payload(payload: Dict[str, Any]) -> None:
    try:
        entries = payload.get("entry") or []
        for entry in entries:
            for event in (entry.get("messaging") or []):
                message = event.get("message") or {}
                if message.get("is_echo") or "text" not in message:
                    continue
                sender_id = ((event.get("sender") or {}).get("id") or "").strip()
                incoming_text = (message.get("text") or "").strip()
                if not sender_id or not incoming_text:
                    continue

                draft = await asyncio.to_thread(draft_english_dm_reply, incoming_text)
                with Session(engine) as session:
                    pending = PendingIgReply(
                        sender_id=sender_id,
                        incoming_text=incoming_text,
                        draft_reply=draft,
                        status="pending",
                    )
                    session.add(pending)
                    session.commit()
                    session.refresh(pending)
                    pending_id = pending.id

                chat_id = _allowed_chat_id_int()
                if not telegram_app or not chat_id:
                    logger.warning("Cannot notify Telegram for IG DM: telegram/chat_id not configured.")
                    continue

                preview = _format_pending_preview(sender_id, incoming_text, draft, pending_id, "pending")
                if IG_AUTO_REPLY:
                    send_result = await send_instagram_dm(sender_id, draft)
                    if send_result.get("status") == "ok":
                        with Session(engine) as session:
                            p = session.get(PendingIgReply, pending_id)
                            if p:
                                p.status = "sent"
                                session.add(p)
                                session.commit()
                        await telegram_app.bot.send_message(chat_id=chat_id, text=preview + "\n\n✅ Auto-sent.")
                    else:
                        await telegram_app.bot.send_message(
                            chat_id=chat_id,
                            text=preview + f"\n\n⚠️ Auto-send failed: {send_result.get('message')}",
                            reply_markup=_ig_keyboard(pending_id),
                        )
                else:
                    await telegram_app.bot.send_message(chat_id=chat_id, text=preview, reply_markup=_ig_keyboard(pending_id))
    except Exception:
        logger.exception("Failed to process Instagram webhook payload")


# -------------------------
# FastAPI app
# -------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global telegram_app, scheduler
    create_db_and_tables()
    logger.info("Database tables ready.")

    if PUBLIC_BASE_URL and TELEGRAM_BOT_TOKEN:
        telegram_app = _build_telegram_application()
        await telegram_app.initialize()
        await telegram_app.start()
        webhook_url = f"{PUBLIC_BASE_URL}{TELEGRAM_WEBHOOK_PATH}"
        await telegram_app.bot.set_webhook(
            url=webhook_url,
            secret_token=TELEGRAM_WEBHOOK_SECRET or None,
            allowed_updates=Update.ALL_TYPES,
        )
        logger.info("Telegram webhook registered at %s", webhook_url)
    else:
        telegram_app = await start_telegram_polling()

    scheduler = await start_scheduler()
    yield

    if scheduler:
        with suppress(Exception):
            scheduler.shutdown(wait=False)
        scheduler = None

    await close_http_client()

    if PUBLIC_BASE_URL and telegram_app:
        with suppress(Exception):
            await telegram_app.bot.delete_webhook(drop_pending_updates=False)
        with suppress(Exception):
            if telegram_app.running:
                await telegram_app.stop()
        with suppress(Exception):
            await telegram_app.shutdown()
        telegram_app = None
    else:
        await stop_telegram_polling(telegram_app)
        telegram_app = None


app = FastAPI(
    title="Personal AI Agent",
    description="Phase 3: 24h tracker, study notes, IG DM drafting with Telegram approval, Render-ready.",
    version="0.3.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, _: None = Depends(require_app_pin)) -> ChatResponse:
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    reply = await asyncio.to_thread(run_agent, message)
    return ChatResponse(reply=reply)


class GoalRequest(BaseModel):
    goal: str = Field(..., min_length=1, description="High-level autonomous goal to plan and execute.")
    max_steps: int = Field(default=6, ge=1, le=6)


@app.get("/brief")
async def brief_endpoint(_: None = Depends(require_app_pin)) -> dict:
    briefing = await asyncio.to_thread(build_morning_briefing)
    return {"briefing": briefing}


@app.post("/goal")
async def goal_endpoint(req: GoalRequest, _: None = Depends(require_app_pin)) -> dict:
    return await asyncio.to_thread(run_autonomous_goal, req.goal.strip(), req.max_steps)


@app.get("/tasks")
async def tasks_endpoint(_: None = Depends(require_app_pin)) -> dict:
    tasks_text = await asyncio.to_thread(list_recent_tasks, 10)
    return {"tasks": tasks_text}


@app.get("/api/24h")
async def api_24h(_: None = Depends(require_app_pin)) -> dict:
    summary = await asyncio.to_thread(get_24h_summary)
    return {"summary": _format_daily_report(summary), "raw": summary}


@app.get("/api/insights")
async def api_insights(_: None = Depends(require_app_pin)) -> dict:
    insights = await asyncio.to_thread(get_ml_productivity_insights, 14)
    return {"insights": format_ml_insights(insights), "raw": insights}


# -------------------------
# PWA / static UI
# -------------------------

@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/manifest.json", include_in_schema=False)
async def serve_manifest() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "manifest.json"), media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
async def serve_sw() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "sw.js"), media_type="application/javascript")


@app.get("/icon.svg", include_in_schema=False)
async def serve_icon() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "icon.svg"), media_type="image/svg+xml")


@app.get("/webhook/instagram")
async def instagram_webhook_verify(request: Request):
    params = request.query_params
    mode = params.get("hub.mode")
    token = params.get("hub.verify_token")
    challenge = params.get("hub.challenge")
    if mode == "subscribe" and token == IG_VERIFY_TOKEN and challenge:
        return PlainTextResponse(content=challenge)
    raise HTTPException(status_code=403, detail="Verification failed.")


@app.post("/webhook/instagram")
async def instagram_webhook_receive(
    request: Request,
    background_tasks: BackgroundTasks,
    x_hub_signature_256: Optional[str] = Header(default=None),
):
    raw_body = await request.body()
    if not verify_meta_signature(raw_body, x_hub_signature_256):
        raise HTTPException(status_code=403, detail="Invalid signature.")
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    # Offload Gemini/DB/Telegram work so Meta gets 200 OK immediately.
    background_tasks.add_task(_process_instagram_payload, payload)
    return {"status": "ok"}


@app.post(TELEGRAM_WEBHOOK_PATH)
async def telegram_webhook_receive(
    request: Request,
    background_tasks: BackgroundTasks,
    x_telegram_bot_api_secret_token: Optional[str] = Header(default=None),
):
    if not PUBLIC_BASE_URL:
        raise HTTPException(status_code=404, detail="Telegram webhook mode is disabled.")
    if not _verify_telegram_webhook_secret(x_telegram_bot_api_secret_token):
        raise HTTPException(status_code=403, detail="Invalid Telegram webhook secret.")
    if not telegram_app:
        raise HTTPException(status_code=503, detail="Telegram app not ready.")

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    # Ack immediately; process update in background to keep webhook fast.
    background_tasks.add_task(_process_telegram_update, payload)
    return {"status": "ok"}

