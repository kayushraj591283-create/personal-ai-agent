from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from googleapiclient.discovery import build

from google_auth import get_google_credentials, SCOPES

# Cache service clients per (name, version) and refresh only when creds expire.
_service_cache: dict[tuple[str, str], Any] = {}
_creds_cache = None


def _clean_text(value: str, field_name: str, max_len: int = 5000) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty.")
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} is too long (max {max_len} characters).")
    return cleaned


def _get_creds_cached():
    global _creds_cache
    # Reuse creds when valid; get_google_credentials() refreshes if expired.
    if _creds_cache is None or not getattr(_creds_cache, "valid", False):
        _creds_cache = get_google_credentials()
        _service_cache.clear()
    return _creds_cache


def _service(name: str, version: str):
    key = (name, version)
    svc = _service_cache.get(key)
    if svc is not None:
        # Ensure creds are still valid; refresh on next call if needed.
        if _creds_cache is not None and getattr(_creds_cache, "valid", False):
            return svc
    creds = _get_creds_cached()
    svc = build(name, version, credentials=creds, cache_discovery=False)
    _service_cache[key] = svc
    return svc


def create_google_doc_note(title: str, content: str) -> Dict[str, Any]:
    """Create a Google Doc in Drive with study notes and return its link."""
    try:
        title_clean = _clean_text(title, "title", max_len=200)
        content_clean = _clean_text(content, "content", max_len=50000)

        docs = _service("docs", "v1")
        drive = _service("drive", "v3")

        doc = docs.documents().create(body={"title": title_clean}).execute()
        doc_id = doc.get("documentId")
        if not doc_id:
            raise RuntimeError("Google Docs API did not return a documentId.")

        requests = [{"insertText": {"location": {"index": 1}, "text": content_clean + "\n"}}]
        docs.documents().batchUpdate(documentId=doc_id, body={"requests": requests}).execute()

        meta = drive.files().get(fileId=doc_id, fields="id,name,webViewLink").execute()
        link = meta.get("webViewLink") or f"https://docs.google.com/document/d/{doc_id}/edit"

        return {"status": "ok", "message": "Google Doc created.", "doc": {"id": doc_id, "title": meta.get("name", title_clean), "url": link}}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def search_google_drive(query: str) -> List[Dict[str, Any]]:
    """Search my Drive files by name/keyword."""
    try:
        q_clean = _clean_text(query, "query", max_len=200)
        safe = q_clean.replace("'", "\\'")
        drive = _service("drive", "v3")
        resp = drive.files().list(
            q=f"name contains '{safe}' and trashed = false",
            pageSize=10,
            fields="files(id,name,mimeType,webViewLink,modifiedTime)",
            orderBy="modifiedTime desc",
        ).execute()
        files = resp.get("files", []) or []
        return [{"id": f.get("id"), "name": f.get("name"), "mimeType": f.get("mimeType"), "url": f.get("webViewLink"), "modifiedTime": f.get("modifiedTime")} for f in files]
    except Exception as exc:
        return [{"status": "error", "message": str(exc)}]


def list_calendar_events(days_ahead: int = 7) -> List[Dict[str, Any]]:
    """List upcoming Google Calendar events."""
    try:
        if not isinstance(days_ahead, int) or isinstance(days_ahead, bool):
            raise ValueError("days_ahead must be an integer.")
        if days_ahead < 1 or days_ahead > 60:
            raise ValueError("days_ahead must be between 1 and 60.")

        calendar = _service("calendar", "v3")
        now = datetime.now(timezone.utc)
        resp = calendar.events().list(
            calendarId="primary",
            timeMin=now.isoformat(),
            timeMax=(now + timedelta(days=days_ahead)).isoformat(),
            singleEvents=True,
            orderBy="startTime",
            maxResults=20,
        ).execute()
        events = resp.get("items", []) or []
        out: List[Dict[str, Any]] = []
        for e in events:
            start = (e.get("start") or {}).get("dateTime") or (e.get("start") or {}).get("date")
            end = (e.get("end") or {}).get("dateTime") or (e.get("end") or {}).get("date")
            out.append({"id": e.get("id"), "title": e.get("summary"), "start": start, "end": end, "location": e.get("location"), "htmlLink": e.get("htmlLink"), "status": e.get("status")})
        return out
    except Exception as exc:
        return [{"status": "error", "message": str(exc)}]


def create_calendar_event(title: str, start_iso: str, end_iso: str) -> Dict[str, Any]:
    """Create a Google Calendar event."""
    try:
        title_clean = _clean_text(title, "title", max_len=200)
        start_dt = datetime.fromisoformat(_clean_text(start_iso, "start_iso", max_len=100).replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(_clean_text(end_iso, "end_iso", max_len=100).replace("Z", "+00:00"))
        if end_dt <= start_dt:
            raise ValueError("end_iso must be after start_iso.")

        calendar = _service("calendar", "v3")
        event = calendar.events().insert(calendarId="primary", body={"summary": title_clean, "start": {"dateTime": start_dt.isoformat()}, "end": {"dateTime": end_dt.isoformat()}}).execute()
        return {"status": "ok", "message": "Calendar event created.", "event": {"id": event.get("id"), "title": event.get("summary"), "start": (event.get("start") or {}).get("dateTime"), "end": (event.get("end") or {}).get("dateTime"), "htmlLink": event.get("htmlLink")}}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def list_recent_emails(limit: int = 5) -> List[Dict[str, Any]]:
    """Read recent/unread Gmail messages (subjects & senders)."""
    try:
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise ValueError("limit must be an integer.")
        if limit < 1 or limit > 20:
            raise ValueError("limit must be between 1 and 20.")

        gmail = _service("gmail", "v1")
        resp = gmail.users().messages().list(userId="me", labelIds=["INBOX"], q="is:unread", maxResults=limit).execute()
        msgs = resp.get("messages", []) or []
        if not msgs:
            resp = gmail.users().messages().list(userId="me", labelIds=["INBOX"], maxResults=limit).execute()
            msgs = resp.get("messages", []) or []

        results: List[Dict[str, Any]] = []
        for m in msgs:
            msg_id = m.get("id")
            if not msg_id:
                continue
            detail = gmail.users().messages().get(userId="me", id=msg_id, format="metadata", metadataHeaders=["From", "Subject", "Date"]).execute()
            headers = {h.get("name", ""): h.get("value", "") for h in (detail.get("payload", {}).get("headers") or [])}
            results.append({"id": msg_id, "threadId": detail.get("threadId"), "from": headers.get("From"), "subject": headers.get("Subject"), "date": headers.get("Date"), "snippet": detail.get("snippet"), "labelIds": detail.get("labelIds", [])})
        return results
    except Exception as exc:
        return [{"status": "error", "message": str(exc)}]


GOOGLE_TOOL_FUNCTIONS = [create_google_doc_note, search_google_drive, list_calendar_events, create_calendar_event, list_recent_emails]
