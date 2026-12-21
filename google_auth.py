from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv

load_dotenv()

# Scopes for Phase 2: Docs (create notes), Drive (search), Calendar, Gmail (read).
SCOPES: list[str] = [
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive.metadata.readonly",
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.readonly",
]

BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_FILE = Path(os.getenv("GOOGLE_CREDENTIALS_FILE", BASE_DIR / "credentials.json"))
TOKEN_FILE = Path(os.getenv("GOOGLE_TOKEN_FILE", BASE_DIR / "token.json"))


def _load_token_info() -> dict[str, Any] | None:
    """Load token info from GOOGLE_TOKEN_JSON env (Render) or local token.json."""
    raw = (os.getenv("GOOGLE_TOKEN_JSON") or "").strip()
    if raw:
        return json.loads(raw)
    if TOKEN_FILE.exists():
        return json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
    return None


def get_google_credentials():
    """Return valid Google OAuth credentials for local dev and Render.

    - If GOOGLE_TOKEN_JSON env var is set, parse it and build credentials from it.
    - Otherwise, load from local token.json.
    - If credentials are expired and have a refresh_token, refresh automatically
      (no disk write) so access tokens stay fresh 24/7 on Render.
    """
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    info = _load_token_info()
    if not info:
        raise RuntimeError(
            "No Google token found. Set GOOGLE_TOKEN_JSON env var or run "
            "`python google_auth.py` locally to create token.json."
        )

    creds = Credentials.from_authorized_user_info(info, SCOPES)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        # Intentionally do NOT write to disk here (Render filesystem is ephemeral;
        # locally the user can re-run google_auth.py if needed).

    if not creds or not creds.valid:
        raise RuntimeError(
            "Google credentials are invalid or expired and could not be refreshed. "
            "Re-run `python google_auth.py` locally to regenerate token.json."
        )

    return creds


def _ensure_local_creds_files_for_setup() -> None:
    if not CREDENTIALS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {CREDENTIALS_FILE}. Download your OAuth Desktop app "
            "credentials.json from Google Cloud Console and place it here."
        )


def run_local_oauth_setup(scopes: Iterable[str] = SCOPES) -> Path:
    """Interactive local OAuth setup: reads credentials.json, saves token.json."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    _ensure_local_creds_files_for_setup()
    flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), list(scopes))
    # Opens a local browser for consent.
    creds = flow.run_local_server(port=0)

    TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return TOKEN_FILE


if __name__ == "__main__":
    path = run_local_oauth_setup()
    print(f"Saved Google OAuth token to: {path}")
    print("For Render, set GOOGLE_TOKEN_JSON to the token.json contents as a single line.")
