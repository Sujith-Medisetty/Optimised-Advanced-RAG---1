"""Start a LOCAL Qdrant server when the app launches, if none is answering (a development convenience).

  * if a server already answers at the URL, nothing is started and nothing will be stopped
  * only localhost addresses are ever started (a remote or managed Qdrant is never touched)
  * a server this process started is stopped when the app closes; one it found running is left running
In production, Qdrant is a managed service or a container: leave QDRANT_BIN unset and this module is not used."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_up(url: str, timeout: float = 1.0) -> bool:
    try:
        return httpx.get(url.rstrip("/") + "/readyz", timeout=timeout).status_code == 200
    except httpx.HTTPError:
        try:  # an older or fake server without /readyz: any answer on the root counts
            return httpx.get(url, timeout=timeout).status_code < 500
        except httpx.HTTPError:
            return False


def ensure_running(url: str, binary: Path, config: Path, wait_seconds: float = 30.0) -> subprocess.Popen[bytes] | None:
    """Returns the process this call started, or None if a server was already answering."""
    if is_up(url):
        return None
    host = urlparse(url).hostname or ""
    if host not in LOCAL_HOSTS:
        raise RuntimeError(f"Qdrant at {url} is not reachable and {host!r} is not a local address, so it will "
                           "not be started from here")
    binary, config = Path(binary).expanduser(), Path(config).expanduser()
    if not binary.exists():
        raise RuntimeError(f"Qdrant binary not found at {binary} (check QDRANT_BIN)")
    log_path = config.parent / "qdrant.log"
    with open(log_path, "ab") as log:
        proc = subprocess.Popen([str(binary), "--config-path", str(config)], cwd=config.parent,
                                stdout=log, stderr=log, stdin=subprocess.DEVNULL)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if is_up(url):
            return proc
        if proc.poll() is not None:
            if is_up(url):  # another app started it at the same moment: use that one
                return None
            raise RuntimeError(f"Qdrant exited with code {proc.returncode} right after starting; see {log_path}")
        time.sleep(0.2)
    stop(proc)
    raise RuntimeError(f"Qdrant did not become ready within {wait_seconds:g}s; see {log_path}")


def stop(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
