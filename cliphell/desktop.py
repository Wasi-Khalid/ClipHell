"""Native desktop shell for ClipHell (macOS & Windows) using pywebview."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import urlparse

import uvicorn

from . import cancel, config


def _pick_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_server(host: str, port: int, timeout: float = 12.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                return
        except OSError:
            time.sleep(0.15)


class DesktopApi:
    """JavaScript bridge exposed as window.pywebview.api."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._window = None
        self._maximized = False

    def attach(self, window) -> None:
        self._window = window

    def platform_tag(self) -> str:
        if sys.platform == "darwin":
            return "mac"
        if os.name == "nt":
            return "win"
        return "linux"

    def minimize_window(self) -> None:
        if self._window:
            self._window.minimize()

    def toggle_maximize(self) -> bool:
        if not self._window:
            return False
        if self._maximized:
            self._window.restore()
            self._maximized = False
        else:
            self._window.maximize()
            self._maximized = True
        return self._maximized

    def close_window(self) -> None:
        cancel.cancel_all()
        if self._window:
            self._window.destroy()

    @staticmethod
    def _suggested_filename(url: str, filename: str = "") -> str:
        clean = Path(filename.strip()).name if filename and filename.strip() != "download" else ""
        if clean and "." in clean:
            return clean
        url_path = urlparse(url).path
        tail = Path(url_path).name
        if tail and "." in tail:
            return tail
        if url_path.rstrip("/").endswith("/zip"):
            return f"{clean or 'cliphell-clips'}.zip"
        return f"{clean or 'clip'}.mp4"

    def save_url(self, url: str, filename: str = "") -> bool:
        if not self._window:
            return False
        parsed = urlparse(url)
        if parsed.scheme and parsed.netloc:
            if parsed.netloc != urlparse(self._base_url).netloc:
                return False
            target = url
        else:
            rel = url if url.startswith("/") else f"/{url}"
            target = f"{self._base_url}{rel}"

        import webview

        suggested = self._suggested_filename(target, filename)
        ext = Path(suggested).suffix
        dlg_type = webview.FileDialog.SAVE if hasattr(webview, "FileDialog") else webview.SAVE_DIALOG
        chosen = self._window.create_file_dialog(dlg_type, save_filename=suggested)
        if not chosen:
            return False
        dest = Path(chosen[0] if isinstance(chosen, (list, tuple)) else chosen)
        if ext and not dest.suffix:
            dest = dest.with_suffix(ext)
        with urllib.request.urlopen(target, timeout=120) as resp, dest.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        return True

    def open_data_dir(self) -> None:
        path = str(config.DATA_DIR)
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", path])

    def open_external(self, url: str) -> None:
        if urlparse(url).scheme in ("http", "https"):
            webbrowser.open(url)

    def youtube_signin(self) -> dict:
        import webview
        from http.cookies import Morsel, SimpleCookie
        from . import source

        def _extract_rows(raw_cookies) -> list[dict]:
            rows: list[dict] = []
            for item in raw_cookies or []:
                if isinstance(item, SimpleCookie):
                    for morsel in item.values():
                        rows.append({
                            "name": morsel.key,
                            "value": morsel.value,
                            "domain": morsel.get("domain", ""),
                            "path": morsel.get("path", "/") or "/",
                            "secure": bool(morsel.get("secure")),
                            "httponly": bool(morsel.get("httponly")),
                            "expires": morsel.get("expires", ""),
                        })
                elif isinstance(item, Morsel):
                    rows.append({
                        "name": item.key,
                        "value": item.value,
                        "domain": item.get("domain", ""),
                        "path": item.get("path", "/") or "/",
                        "secure": bool(item.get("secure")),
                        "httponly": bool(item.get("httponly")),
                        "expires": item.get("expires", ""),
                    })
                elif isinstance(item, dict):
                    rows.append(dict(item))
            return rows

        closed = threading.Event()
        win = webview.create_window(
            "Sign in to YouTube | ClipHell",
            "https://accounts.google.com/ServiceLogin?continue=https%3A%2F%2Fwww.youtube.com%2F",
            width=520,
            height=720,
            background_color="#09090b",
            text_select=True,
        )
        if not win:
            return {"ok": False, "error": "Could not open sign-in window."}
        win.events.closed += lambda: closed.set()

        deadline = time.monotonic() + 300
        while not closed.wait(0.7) and time.monotonic() < deadline:
            try:
                cur = (win.get_current_url() or "").lower()
            except Exception:
                continue
            if "youtube.com/" not in cur or "accounts.google.com" in cur:
                continue
            try:
                rows = _extract_rows(win.get_cookies())
                if not rows:
                    continue
                ok, _msg = source.save_webview_cookies(rows)
            except Exception:
                continue
            if ok:
                try:
                    win.destroy()
                except Exception:
                    pass
                return {"ok": True, **source.cookies_status()}

        if not closed.is_set():
            try:
                win.destroy()
            except Exception:
                pass
        return {"ok": False, "error": "Sign-in closed before YouTube login finished.", **source.cookies_status()}


_popen_patched = False


def hide_child_consoles(force: bool = False) -> bool:
    """Prevent third-party libraries (e.g. yt-dlp) from flashing cmd windows on Windows."""
    global _popen_patched
    if _popen_patched:
        return True
    if os.name != "nt" and not force:
        return False
    orig_popen = subprocess.Popen
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    new_console = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010)
    detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)

    class _SilentPopen(orig_popen):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            flags = kwargs.get("creationflags", 0)
            if os.name == "nt" and not (flags & (new_console | detached)):
                kwargs["creationflags"] = flags | no_win
            super().__init__(*args, **kwargs)

    subprocess.Popen = _SilentPopen  # type: ignore[assignment]
    _popen_patched = True
    return True


def configure_native_window(window) -> None:
    """Apply platform-native dark chrome polish on macOS when available."""
    if sys.platform != "darwin":
        return
    try:
        native = getattr(window, "native", None)
        if native is None:
            return
        from AppKit import NSAppearance, NSAppearanceNameDarkAqua  # type: ignore[import-not-found]

        appearance = NSAppearance.appearanceNamed_(NSAppearanceNameDarkAqua)
        if appearance is not None:
            native.setAppearance_(appearance)
    except Exception:
        pass


def main() -> None:
    import multiprocessing
    import webview
    from .api import app

    multiprocessing.freeze_support()
    hide_child_consoles()
    port = _pick_port(8765)
    base_url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True, name="cliphell-http")
    thread.start()
    _wait_server("127.0.0.1", port)

    webview.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] = True
    bridge = DesktopApi(base_url)
    window = webview.create_window(
        "ClipHell",
        base_url,
        width=1380,
        height=880,
        min_size=(960, 620),
        frameless=True,
        easy_drag=False,
        background_color="#0B0B0D",
        text_select=True,
        js_api=bridge,
    )
    bridge.attach(window)
    window.events.shown += lambda: configure_native_window(window)
    window.events.closed += lambda: cancel.cancel_all()

    storage = config.DATA_DIR / "webview"
    storage.mkdir(parents=True, exist_ok=True)
    try:
        webview.start(private_mode=False, storage_path=str(storage))
    finally:
        cancel.cancel_all()
        server.should_exit = True
        thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
