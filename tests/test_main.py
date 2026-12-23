"""Launcher behaviour: the browser is opened only once the server is actually
listening, and a failed open degrades to a clear, usable message instead of a
silent blank app (the "starts fine but no window ever opens" bug)."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import cursbreaker.__main__ as m


def test_wait_until_serving_detects_a_live_port():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    port = srv.getsockname()[1]
    try:
        assert m._wait_until_serving("127.0.0.1", port, timeout=2.0) is True
    finally:
        srv.close()


def test_wait_until_serving_times_out_on_a_dead_port():
    # Nothing is listening on port 1 -> never connects -> False within the timeout.
    assert m._wait_until_serving("127.0.0.1", 1, timeout=0.5) is False


def test_open_browser_waits_for_ready_then_opens(monkeypatch):
    monkeypatch.setattr(m, "_wait_until_serving", lambda *a, **k: True)
    opened = {}
    monkeypatch.setattr(m.webbrowser, "open", lambda url, **k: opened.setdefault("url", url) or True)
    m._open_browser_when_ready("http://127.0.0.1:9000/", "127.0.0.1", 9000)
    assert opened["url"] == "http://127.0.0.1:9000/"


def test_open_browser_prints_url_when_open_fails(monkeypatch, capsys):
    monkeypatch.setattr(m, "_wait_until_serving", lambda *a, **k: True)
    monkeypatch.setattr(m.webbrowser, "open", lambda *a, **k: False)  # no browser found
    m._open_browser_when_ready("http://127.0.0.1:8765/", "127.0.0.1", 8765)
    out = capsys.readouterr().out
    assert "Couldn't open a browser" in out and "http://127.0.0.1:8765/" in out


def test_open_browser_prints_url_when_open_raises(monkeypatch, capsys):
    monkeypatch.setattr(m, "_wait_until_serving", lambda *a, **k: True)

    def _boom(*a, **k):
        raise RuntimeError("no display")

    monkeypatch.setattr(m.webbrowser, "open", _boom)
    m._open_browser_when_ready("http://127.0.0.1:8765/", "127.0.0.1", 8765)
    assert "http://127.0.0.1:8765/" in capsys.readouterr().out


def test_open_browser_skips_opening_a_dead_server(monkeypatch):
    monkeypatch.setattr(m, "_wait_until_serving", lambda *a, **k: False)
    tried = {"open": False}
    monkeypatch.setattr(m.webbrowser, "open", lambda *a, **k: tried.__setitem__("open", True))
    m._open_browser_when_ready("http://127.0.0.1:8765/", "127.0.0.1", 8765)
    assert tried["open"] is False  # never opens a browser on a port that never came up


class _Answer(BaseHTTPRequestHandler):
    title = "CursBreaker"

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"info": {"title": self.title}}).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def running_app():
    """A stand-in for a CursBreaker that is already open."""
    server = HTTPServer(("127.0.0.1", 0), _Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.shutdown()
    server.server_close()


def test_already_running_recognises_only_cursbreaker(running_app, monkeypatch):
    url = f"http://127.0.0.1:{running_app}/"
    assert m._already_running(url) is True
    monkeypatch.setattr(_Answer, "title", "Some other program")
    assert m._already_running(url) is False
    assert m._already_running("http://127.0.0.1:1/") is False


def test_a_running_copy_is_found_on_a_network_that_uses_a_proxy(running_app, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1/")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1/")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr("urllib.request._opener", None)  # which remembers the settings
    assert m._already_running(f"http://127.0.0.1:{running_app}/") is True


def test_a_copy_too_busy_to_answer_counts_as_running(monkeypatch):
    # It accepts the connection but is in the middle of a page. Its files must not
    # be taken for leftovers.
    monkeypatch.setattr(m, "_ANSWER_WITHIN", 0.2)
    with socket.create_server(("127.0.0.1", 0)) as busy:
        assert m._already_running(f"http://127.0.0.1:{busy.getsockname()[1]}/") is True


def test_opening_the_app_twice_shows_the_first_and_touches_nothing(running_app, monkeypatch, capsys):
    # A second launch used to delete the files the first one was working on.
    from cursbreaker import server

    def unwanted(*args, **kwargs):
        raise AssertionError("a second launch must not get this far")

    monkeypatch.setattr(server, "sweep_stale_workspaces", unwanted)
    monkeypatch.setattr("uvicorn.run", unwanted)
    opened = []
    monkeypatch.setattr(m.webbrowser, "open", lambda url, **kwargs: opened.append(url) or True)
    monkeypatch.setattr("sys.argv", ["cursbreaker", "--port", str(running_app)])
    m.main()
    assert opened == [f"http://127.0.0.1:{running_app}/"]
    assert "already running" in capsys.readouterr().out
