"""The app starts a LOCAL Qdrant server only when none answers, never touches one that is already running, and
stops only a server it started itself."""

from __future__ import annotations

import socket
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from rag.index.qdrant_launcher import ensure_running, is_up, stop

FAKE = """#!{python}
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

port = int(open(sys.argv[2]).read().split("port:")[1].split()[0])


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def fake(tmp_path: Path) -> tuple[Path, Path, str]:
    port = free_port()
    binary = tmp_path / "qdrant"
    binary.write_text(FAKE.format(python=sys.executable))
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    config = tmp_path / "config.yaml"
    config.write_text(f"port: {port}\n")
    return binary, config, f"http://127.0.0.1:{port}"


def test_starts_the_server_when_nothing_answers_and_stops_it_afterwards(fake) -> None:  # type: ignore[no-untyped-def]
    binary, config, url = fake
    assert not is_up(url)
    proc = ensure_running(url, binary, config, wait_seconds=15)
    try:
        assert proc is not None and is_up(url)
    finally:
        stop(proc)
    assert not is_up(url) and proc.poll() is not None


def test_an_already_running_server_is_left_alone(fake, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    binary, config, url = fake
    port = int(url.rsplit(":", 1)[1])

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def no_popen(*a: object, **k: object) -> None:
        raise AssertionError("must not start a second server")

    monkeypatch.setattr(subprocess, "Popen", no_popen)
    try:
        assert ensure_running(url, binary, config) is None
    finally:
        server.shutdown()
        server.server_close()


def test_it_refuses_to_start_a_server_for_a_remote_address(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not a local address"):
        ensure_running("http://qdrant.example.com:6333", tmp_path / "qdrant", tmp_path / "c.yaml")


def test_a_server_that_exits_immediately_gives_a_clear_error(tmp_path: Path) -> None:
    binary = tmp_path / "qdrant"
    binary.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    config = tmp_path / "config.yaml"
    config.write_text("port: 1\n")
    with pytest.raises(RuntimeError, match="exited"):
        ensure_running(f"http://127.0.0.1:{free_port()}", binary, config, wait_seconds=5)


def test_a_missing_binary_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not found"):
        ensure_running(f"http://127.0.0.1:{free_port()}", tmp_path / "nope", tmp_path / "c.yaml")


def test_build_app_stops_a_server_it_started_if_the_app_cannot_be_built(fake, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from rag.app import build_app
    from rag.config import Settings

    binary, config, url = fake  # the fake answers HTTP but is not a real Qdrant, so building the index fails
    cfg = Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing", hashing_dimension=96,  # type: ignore[call-arg]
                   reranker="lexical", index_backend="qdrant", qdrant_url=url, qdrant_bin=binary,
                   qdrant_config=config)
    with pytest.raises(Exception):  # noqa: B017, PT011
        build_app(cfg)
    assert not is_up(url)  # the process the app started was cleaned up
