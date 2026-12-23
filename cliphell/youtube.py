"""Optional YouTube OAuth connection and Shorts upload helper."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Sequence

from . import config

TOKEN_PATH: Path = config.DATA_DIR / "youtube_oauth.json"


class YouTubeNotConfiguredError(RuntimeError):
    """Raised when YouTube OAuth client credentials are missing."""


def _client_config() -> Optional[dict]:
    cid = os.environ.get("YOUTUBE_CLIENT_ID", "").strip()
    secret = os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
    if not cid or not secret:
        return None
    return {"client_id": cid, "client_secret": secret}


def youtube_status() -> dict:
    configured = _client_config() is not None
    connected = TOKEN_PATH.is_file()
    return {
        "configured": configured,
        "connected": connected,
        "message": (
            "Connected"
            if connected
            else ("Ready to connect" if configured else "Set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET to enable upload")
        ),
    }


def start_oauth(redirect_uri: str) -> str:
    cfg = _client_config()
    if not cfg:
        raise YouTubeNotConfiguredError("YouTube OAuth credentials are not configured.")
    from urllib.parse import urlencode

    params = {
        "client_id": cfg["client_id"],
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "https://www.googleapis.com/auth/youtube.upload",
        "access_type": "offline",
        "prompt": "consent",
    }
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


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
        body["status"]["publishAt"] = publish_at
        body["status"]["privacyStatus"] = "private"
    return body


def upload_clip(video_path: Path, metadata: dict) -> dict:
    if not _client_config():
        raise YouTubeNotConfiguredError("YouTube OAuth credentials are not configured.")
    if not TOKEN_PATH.is_file():
        raise RuntimeError("YouTube account is not connected.")
    token_data = json.loads(TOKEN_PATH.read_text(encoding="utf-8"))
    access_token = token_data.get("access_token", "")
    if not access_token:
        raise RuntimeError("Stored YouTube OAuth token is missing access_token.")

    import requests

    init_resp = requests.post(
        "https://www.googleapis.com/upload/youtube/v3/videos",
        params={"uploadType": "resumable", "part": "snippet,status"},
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(video_path.stat().st_size),
            "X-Upload-Content-Type": "video/mp4",
        },
        json=metadata,
        timeout=30,
    )
    init_resp.raise_for_status()
    upload_url = init_resp.headers["Location"]
    with video_path.open("rb") as fh:
        up_resp = requests.put(
            upload_url,
            headers={"Content-Type": "video/mp4"},
            data=fh,
            timeout=600,
        )
    up_resp.raise_for_status()
    return up_resp.json()
