"""Offline QA: with no network, the default (local) configuration works end to
end over real sockets and never tries to reach the internet. A cloud provider
or a missing speech model fails with an actionable message."""

import base64
import ipaddress
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from fastapi.testclient import TestClient
from huggingface_hub.errors import LocalEntryNotFoundError

from app.api import create_app
from app.main import build_context
from app.stt.engine import friendly_load_error, load_whisper

from .conftest import TOKEN, FakeWhisper, wait_for
from .fakes import FakeOllama, mock_json_handler


class Offline:
    """Blocks and records every connection or DNS lookup that leaves this machine."""

    def __init__(self, monkeypatch):
        self.attempts: list[str] = []
        real_connect, real_gai = socket.socket.connect, socket.getaddrinfo

        def local(host) -> bool:
            if host in ("localhost", "") or str(host).endswith(".localhost"):
                return True
            try:
                return ipaddress.ip_address(host).is_loopback
            except ValueError:
                return False

        def connect(sock, address):
            host = address[0] if isinstance(address, tuple) else address
            if isinstance(host, str) and not host.startswith("/") and not local(host):
                self.attempts.append(f"connect {host}")
                raise OSError(101, "Network is unreachable (offline test)")
            return real_connect(sock, address)

        def getaddrinfo(host, *a, **kw):
            if host is not None and not local(host if isinstance(host, str) else host.decode()):
                self.attempts.append(f"dns {host}")
                raise socket.gaierror(socket.EAI_NONAME, "offline test: no DNS")
            return real_gai(host, *a, **kw)

        monkeypatch.setattr(socket.socket, "connect", connect)
        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


class LocalOllama:
    """The Ollama emulator served over a real HTTP socket on 127.0.0.1."""

    def __init__(self, fake: FakeOllama):
        outer = fake

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                n = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(n) if n else b""
                req = httpx.Request(self.command, f"http://127.0.0.1{self.path}", content=body)
                try:
                    resp = outer(req)
                except httpx.ConnectError:
                    self.close_connection = True
                    return
                data = resp.read()
                self.send_response(resp.status_code)
                self.send_header("content-type", resp.headers.get("content-type", "application/json"))
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture()
def offline_app(tmp_path, monkeypatch):
    offline = Offline(monkeypatch)
    fake = FakeOllama(json_handler=mock_json_handler(follow_up=None))
    server = LocalOllama(fake)
    ctx = build_context(tmp_path, TOKEN, whisper_loader=FakeWhisper())  # real httpx, no transport override
    s = ctx.settings.get()
    s.ai.ollama.base_url = server.url
    s.ai.ollama.model = "llama3.2:3b"
    ctx.settings.save(s)
    with TestClient(create_app(ctx)) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        yield client, ctx, offline, fake
    server.close()
    ctx.db.close()


def test_local_configuration_works_offline_and_never_leaves_the_machine(offline_app):
    client, ctx, offline, fake = offline_app
    assert client.get("/providers/ollama/health").json()["ok"] is True
    assert client.get("/system").status_code == 200

    # Live interview: typed question → streamed answer from the local model.
    client.post("/live/start", json={"sources": ["mic"]})
    client.post("/live/ask", json={"question": "What is a race condition?"})
    a = wait_for(lambda: (x := client.get("/live/state").json()["answers"][-1])["status"] == "done" and x)
    assert a["text"] == fake.answer
    client.post("/live/stop")

    # Mock interview: plan, answer, evaluate, report.
    m = client.post("/mock/start", json={"category": "Python", "durationMin": 5}).json()
    r = client.post(f"/mock/{m['id']}/answer", json={"questionId": m["current"]["id"], "answer": "a good answer"}).json()
    assert r["evaluation"]["score"] == 8
    assert client.post(f"/mock/{m['id']}/finish").json()["report"] is not None

    # Resume: local extraction + preparation with the local model.
    c = client.post("/contexts", json={"name": "Acme"}).json()
    cv = "Jane Doe\nEXPERIENCE\nEngineer, Globex\n2019 - 2023\n- Built billing in Django"
    client.put(f"/contexts/{c['id']}/resume", json={"filename": "cv.txt", "dataBase64": base64.b64encode(cv.encode()).decode()})
    assert client.post(f"/contexts/{c['id']}/resume/prepare", json={"kind": "introduction"}).status_code == 200

    assert offline.attempts == []  # nothing tried to reach the internet
    assert len([q for q in fake.requests if q["path"] == "/api/chat"]) >= 4  # …and the local model really was used


def test_cloud_provider_offline_fails_with_an_actionable_message(offline_app):
    client, ctx, offline, _ = offline_app
    ctx.vault.set("openai", "sk-test")
    s = client.get("/settings").json()
    s["ai"]["provider"] = "openai"
    s["ai"]["openai"]["model"] = "gpt-4.1-mini"
    s["ai"]["maxRetries"] = 0
    s["privacy"]["cloudConsent"] = True
    client.put("/settings", json=s)

    h = client.get("/providers/openai/health").json()
    assert h["ok"] is False and h["reachable"] is False and "internet connection" in h["message"]
    client.post("/live/start", json={"sources": ["mic"]})
    client.post("/live/ask", json={"question": "What is a race condition?"})
    a = wait_for(lambda: (x := client.get("/live/state").json()["answers"][-1])["status"] == "error" and x)
    assert a["error"]["kind"] == "connection" and "internet connection" in a["error"]["message"]
    client.post("/live/stop")
    assert offline.attempts and all("openai.com" in x for x in offline.attempts)  # only the provider the user chose


def test_cached_speech_model_loads_without_the_network(tmp_path):
    calls = []

    def factory(model, **kw):
        calls.append(kw.get("local_files_only", False))
        return "model"

    assert load_whisper("small", "cpu", "int8", tmp_path, factory) == "model"
    assert calls == [True]  # the cache was enough: no download attempted


def test_missing_speech_model_offline_explains_what_to_do(tmp_path):
    calls = []

    def factory(model, **kw):
        calls.append(kw.get("local_files_only", False))
        raise LocalEntryNotFoundError("Cannot find an appropriate cached snapshot folder ... check your connection")

    with pytest.raises(LocalEntryNotFoundError) as e:
        load_whisper("small", "cpu", "int8", tmp_path, factory)
    assert calls == [True, False]  # cache first, then one download attempt
    msg = friendly_load_error(e.value, "small", "cpu")
    assert "hasn't been downloaded yet" in msg and "485 MB" in msg and "works offline" in msg


def test_a_broken_cached_model_is_reported_not_re_downloaded(tmp_path):
    calls = []

    def factory(model, **kw):
        calls.append(kw.get("local_files_only", False))
        raise RuntimeError("Unable to open file 'model.bin'")

    with pytest.raises(RuntimeError):
        load_whisper("small", "cpu", "int8", tmp_path, factory)
    assert calls == [True]
