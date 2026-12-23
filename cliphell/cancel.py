"""Per-job cancellation registry and managed subprocess execution."""
from __future__ import annotations

import contextvars
import os
import signal
import subprocess
import threading
from typing import Any, Optional, Sequence

_current_job: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "cliphell_current_job", default=None
)

_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class JobCancelledError(RuntimeError):
    """Raised when a running job is cancelled by the user or on shutdown."""


class _Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled: set[str] = set()
        self._procs: dict[str, set[subprocess.Popen]] = {}

    def begin(self, job_id: str) -> None:
        with self._lock:
            self._cancelled.discard(job_id)
            self._procs.setdefault(job_id, set())

    def finish(self, job_id: str) -> None:
        with self._lock:
            self._cancelled.discard(job_id)
            self._procs.pop(job_id, None)

    def is_cancelled(self, job_id: Optional[str]) -> bool:
        if not job_id:
            return False
        with self._lock:
            return job_id in self._cancelled

    def cancel(self, job_id: str) -> int:
        with self._lock:
            self._cancelled.add(job_id)
            procs = list(self._procs.get(job_id, ()))
        return self._terminate_many(procs)

    def cancel_all(self) -> int:
        with self._lock:
            all_procs: list[subprocess.Popen] = []
            for jid in list(self._procs.keys()):
                self._cancelled.add(jid)
                all_procs.extend(self._procs.get(jid, ()))
        return self._terminate_many(all_procs)

    def attach(self, job_id: Optional[str], proc: subprocess.Popen) -> None:
        if not job_id:
            return
        with self._lock:
            already_cancelled = job_id in self._cancelled
            if not already_cancelled:
                self._procs.setdefault(job_id, set()).add(proc)
        if already_cancelled:
            self._terminate_one(proc)
            raise JobCancelledError(f"Job {job_id} was cancelled")

    def detach(self, job_id: Optional[str], proc: subprocess.Popen) -> None:
        if not job_id:
            return
        with self._lock:
            bucket = self._procs.get(job_id)
            if bucket is not None:
                bucket.discard(proc)

    @staticmethod
    def _terminate_one(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_NO_WINDOW,
                    timeout=3.0,
                )
            else:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _terminate_many(self, procs: list[subprocess.Popen]) -> int:
        count = 0
        for p in procs:
            if p.poll() is None:
                self._terminate_one(p)
                count += 1
        return count


_registry = _Registry()


def bind_job(job_id: str) -> contextvars.Token:
    _registry.begin(job_id)
    return _current_job.set(job_id)


def unbind_job(token: contextvars.Token, job_id: str) -> None:
    try:
        _current_job.reset(token)
    finally:
        _registry.finish(job_id)


def active_job_id() -> Optional[str]:
    return _current_job.get()


def is_cancelled(job_id: Optional[str] = None) -> bool:
    return _registry.is_cancelled(job_id if job_id is not None else active_job_id())


def raise_if_cancelled(job_id: Optional[str] = None) -> None:
    jid = job_id if job_id is not None else active_job_id()
    if _registry.is_cancelled(jid):
        raise JobCancelledError(f"Job {jid} was cancelled")


def cancel_job(job_id: str) -> int:
    return _registry.cancel(job_id)


def cancel_all() -> int:
    return _registry.cancel_all()


def popen_flags() -> int:
    return _NO_WINDOW


def _session_kwargs(kwargs: dict[str, Any]) -> None:
    if _NO_WINDOW and "creationflags" not in kwargs:
        kwargs["creationflags"] = _NO_WINDOW
    if os.name != "nt" and "start_new_session" not in kwargs:
        kwargs["start_new_session"] = True


def track_popen(cmd: Sequence[str], **kwargs: Any) -> subprocess.Popen:
    raise_if_cancelled()
    _session_kwargs(kwargs)
    proc = subprocess.Popen(list(cmd), **kwargs)
    _registry.attach(active_job_id(), proc)
    return proc


def untrack_popen(proc: subprocess.Popen) -> None:
    _registry.detach(active_job_id(), proc)


def run_managed(
    cmd: Sequence[str],
    *,
    capture_output: bool = True,
    text: bool = True,
    timeout: Optional[float] = None,
    check: bool = False,
    **kwargs: Any,
) -> subprocess.CompletedProcess:
    raise_if_cancelled()
    _session_kwargs(kwargs)
    if capture_output:
        kwargs.setdefault("stdout", subprocess.PIPE)
        kwargs.setdefault("stderr", subprocess.PIPE)
    proc = subprocess.Popen(list(cmd), text=text, **kwargs)
    jid = active_job_id()
    _registry.attach(jid, proc)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _registry._terminate_one(proc)
        raise
    finally:
        _registry.detach(jid, proc)
    raise_if_cancelled(jid)
    result = subprocess.CompletedProcess(list(cmd), proc.returncode, stdout, stderr)
    if check and result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, list(cmd), stdout, stderr)
    return result
