# Personal AI Agent (Phase 1)

FastAPI + SQLModel + Gemini (`gemini-2.5-flash`) agent with Telegram control.

## Features
- **24-hour progress tracker**: logs activities to `DailyLog` and summarizes last 24h (totals per category, % of 1440 minutes, unlogged time).
- **Study notes**: saves structured Markdown notes to DB (`StudyNote`) and `./notes/*.md`.
- **Instagram reply drafting**: the Gemini agent drafts a natural, human-like English reply and passes it to a formatter tool (no nested LLM call).

## Setup (local)

```powershell
cd C:\dev\personal-ai-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env  # then edit .env with your keys
```

Set in `.env`:
- `GEMINI_API_KEY` (required)
- `DATABASE_URL` (default `sqlite:///./agent.db`; Postgres URL works for Render)
- `TELEGRAM_BOT_TOKEN` (optional, enables Telegram polling)
- `ALLOWED_TELEGRAM_CHAT_ID` (your chat ID; bot ignores everyone else)

## Run

```powershell
uvicorn main:app --reload
```

- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

## Test via /chat

POST `http://127.0.0.1:8000/chat`

```json
{ "message": "Log 45 minutes of DSA study in category study" }
```

```json
{ "message": "How is my last 24 hours looking?" }
```

```json
{ "message": "Save a study note on Binary Search with key points and a small example" }
```

```json
{ "message": "Draft an Instagram reply to Alex who said: 'hey, are you coming tonight?'" }
```

## Telegram
When `TELEGRAM_BOT_TOKEN` and `ALLOWED_TELEGRAM_CHAT_ID` are set, the bot starts polling on app startup.
Only messages from `ALLOWED_TELEGRAM_CHAT_ID` are processed; others are silently ignored.
Send `/start` or any text command from your phone.

## Notes
- DB tables are created automatically on startup.
- For Postgres (Render), set `DATABASE_URL` to your Postgres connection string.
