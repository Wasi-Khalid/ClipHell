"""Optional YouTube OAuth connection and Shorts upload helper."""
from __future__ import annotations

import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

from . import config

TOKEN_PATH: Path = config.DATA_DIR / "youtube_oauth.json"
_oauth_states_lock = threading.Lock()
_oauth_states: dict[str, tuple[str, float]] = {}


class YouTubeNotConfiguredError(RuntimeError):
    """Raised when YouTube OAuth client credentials are missing."""


class YouTubeAuthError(RuntimeError):
    """Raised when OAuth state validation or token exchange fails."""


def _client_config() -> Optional[dict]:
    cid = os.environ.get("YOUTUBE_CLIENT_ID", "").strip()
    secret = os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
    if not cid or not secret:
        return None
    return {"client_id": cid, "client_secret": secret}


def youtube_status() -> dict:
    configured = _client_config() is not None
    connected = TOKEN_PATH.is_file()
    channel = ""
    if connected:
        try:
            channel = str(json.loads(TOKEN_PATH.read_text(encoding="utf-8")).get("channel_title", ""))
        except Exception:
            channel = ""
    return {
        "configured": configured,
        "connected": connected,
        "channel": channel,
        "message": (
            f"Connected{f' as {channel}' if channel else ''}"
            if connected
            else ("Ready to connect" if configured else "Set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET to enable upload")
        ),
    }


def start_oauth(redirect_uri: str) -> str:
    cfg = _client_config()
    if not cfg:
        raise YouTubeNotConfiguredError("YouTube OAuth credentials are not configured.")
    from urllib.parse import urlencode

    state = secrets.token_urlsafe(24)
    with _oauth_states_lock:
        _oauth_states[state] = (redirect_uri, time.time() + 600)

    params = {
        "client_id": cfg["client_id"],
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "state": state,
        "scope": "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly",
        "access_type": "offline",
        "prompt": "consent",
    }
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


def _write_token_atomic(payload: dict) -> None:
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = TOKEN_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, TOKEN_PATH)


def finish_oauth(code: str, state: str) -> dict:
    """Validate CSRF state, exchange auth code for tokens, and persist channel info."""
    cfg = _client_config()
    if not cfg:
        raise YouTubeNotConfiguredError("YouTube OAuth credentials are not configured.")
    with _oauth_states_lock:
        oauth_state = _oauth_states.pop(state, None)
    if oauth_state is None:
        raise YouTubeAuthError("Invalid or expired OAuth state. Try connecting again.")
    redirect_uri, expires_at = oauth_state
    if time.time() >= expires_at:
        raise YouTubeAuthError("Invalid or expired OAuth state. Try connecting again.")

    import requests

    tok_resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "code": code,
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=30,
    )
    if tok_resp.status_code != 200:
        raise YouTubeAuthError(f"Token exchange failed (HTTP {tok_resp.status_code}).")
    tokens = tok_resp.json()
    access_token = tokens.get("access_token")
    if not access_token:
        raise YouTubeAuthError("OAuth response did not include an access token.")

    channel_title = ""
    try:
        ch_resp = requests.get(
            "https://www.googleapis.com/youtube/v3/channels",
            params={"part": "snippet", "mine": "true"},
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15,
        )
        if ch_resp.status_code == 200:
            items = ch_resp.json().get("items") or []
            if items:
                channel_title = str(items[0].get("snippet", {}).get("title", ""))
    except Exception:
        pass

    saved = dict(tokens)
    expires_in = int(saved.get("expires_in") or 3600)
    saved["expires_at"] = round(time.time() + max(60, expires_in - 60), 1)
    saved["channel_title"] = channel_title
    _write_token_atomic(saved)
    return youtube_status()


def refresh_access_token(token_data: dict) -> dict:
    """Use stored refresh_token to mint a fresh access_token and persist it."""
    cfg = _client_config()
    if not cfg:
        raise YouTubeNotConfiguredError("YouTube OAuth credentials are not configured.")
    refresh_tok = str(token_data.get("refresh_token") or "").strip()
    if not refresh_tok:
        raise YouTubeAuthError("YouTube session expired and no refresh token is stored. Reconnect your account.")

    import requests

    resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "refresh_token": refresh_tok,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    if resp.status_code != 200:
        raise YouTubeAuthError(f"Could not refresh YouTube token (HTTP {resp.status_code}). Reconnect your account.")
    fresh = resp.json()
    new_access = fresh.get("access_token")
    if not new_access:
        raise YouTubeAuthError("Token refresh response did not include an access token.")

    updated = dict(token_data)
    updated["access_token"] = new_access
    expires_in = int(fresh.get("expires_in") or 3600)
    updated["expires_at"] = round(time.time() + max(60, expires_in - 60), 1)
    if fresh.get("refresh_token"):
        updated["refresh_token"] = fresh["refresh_token"]
    _write_token_atomic(updated)
    return updated


def ensure_valid_access_token(force_refresh: bool = False) -> str:
    """Return a non-expired access token, refreshing automatically when needed."""
    if not TOKEN_PATH.is_file():
        raise RuntimeError("YouTube account is not connected.")
    token_data = json.loads(TOKEN_PATH.read_text(encoding="utf-8"))
    expires_at = float(token_data.get("expires_at") or 0.0)
    if force_refresh or not token_data.get("access_token") or (expires_at and time.time() >= expires_at):
        token_data = refresh_access_token(token_data)
    access_token = str(token_data.get("access_token") or "")
    if not access_token:
        raise YouTubeAuthError("Stored YouTube OAuth token is missing access_token.")
    return access_token


def disconnect() -> dict:
    TOKEN_PATH.unlink(missing_ok=True)
    return youtube_status()


def build_metadata(
    title: str,
    description: str,
    hashtags: Sequence[str],
    *,
    privacy: str = "private",
    publish_at: Optional[str] = None,
    made_for_kids: bool = False,
    source_url: str = "",
    add_source_link: bool = False,
) -> dict:
    tags = [str(t).lstrip("#").strip() for t in hashtags if str(t).strip()][:15]
    desc_parts = [description.strip()] if description.strip() else []
    if add_source_link and source_url.strip():
        desc_parts.append(f"Source: {source_url.strip()}")
    if tags:
        desc_parts.append(" ".join(f"#{t}" for t in tags))
    body: dict = {
        "snippet": {
            "title": (title.strip() or "ClipHell Short")[:100],
            "description": "\n\n".join(desc_parts)[:5000],
            "tags": tags,
            "categoryId": "20",
        },
        "status": {
            "privacyStatus": privacy if privacy in ("private", "unlisted", "public") else "private",
            "selfDeclaredMadeForKids": bool(made_for_kids),
        },
    }
    if publish_at:
        from datetime import datetime, timezone

        if body["status"]["privacyStatus"] != "public":
            raise ValueError("Scheduled videos go public automatically; set privacy to Public or post now.")
        raw_pa = str(publish_at).strip()
        try:
            dt = datetime.fromisoformat(raw_pa.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("Schedule time must be a valid ISO-8601 timestamp with timezone.") from exc
        if dt.tzinfo is None:
            raise ValueError("Schedule time must include a timezone offset.")
        if dt <= datetime.now(timezone.utc):
            raise ValueError("Schedule time must be in the future.")
        body["status"]["publishAt"] = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        body["status"]["privacyStatus"] = "private"
    return body


def upload_clip(video_path: Path, metadata: dict, *, max_retries: int = 4) -> dict:
    if not _client_config():
        raise YouTubeNotConfiguredError("YouTube OAuth credentials are not configured.")
    access_token = ensure_valid_access_token()

    import random
    import requests

    def _init_session(tok: str):
        return requests.post(
            "https://www.googleapis.com/upload/youtube/v3/videos",
            params={"uploadType": "resumable", "part": "snippet,status"},
            headers={
                "Authorization": f"Bearer {tok}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(video_path.stat().st_size),
                "X-Upload-Content-Type": "video/mp4",
            },
            json=metadata,
            timeout=30,
        )

    init_resp = _init_session(access_token)
    if init_resp.status_code == 401:
        access_token = ensure_valid_access_token(force_refresh=True)
        init_resp = _init_session(access_token)
    init_resp.raise_for_status()
    upload_url = init_resp.headers["Location"]
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            with video_path.open("rb") as fh:
                up_resp = requests.put(
                    upload_url,
                    headers={"Content-Type": "video/mp4"},
                    data=fh,
                    timeout=600,
                )
            if up_resp.status_code in (500, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(16.0, random.uniform(0.5, 1.0) * (2 ** attempt)))
                continue
            up_resp.raise_for_status()
            return up_resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(min(16.0, random.uniform(0.5, 1.0) * (2 ** attempt)))
    raise RuntimeError(f"YouTube upload failed: {last_exc}")
