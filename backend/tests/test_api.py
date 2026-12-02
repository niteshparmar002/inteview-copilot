import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api import create_app


def test_health_is_public(ctx):
    with TestClient(create_app(ctx)) as c:
        assert c.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("header", [None, "Bearer wrong", "test-token"])
def test_auth_required(ctx, header):
    with TestClient(create_app(ctx)) as c:
        headers = {"Authorization": header} if header else {}
        assert c.get("/settings", headers=headers).status_code == 401


def test_settings_defaults_roundtrip_and_validation(client):
    s = client.get("/settings").json()
    assert s["stt"] == {"model": "small", "language": None, "device": "auto", "computeType": "auto"}
    assert s["ai"]["provider"] == "ollama"
    assert s["audio"] == {"captureMode": "both", "inputDeviceId": None, "systemDeviceId": None, "chunkMs": 100}
    assert s["privacy"]["cloudConsent"] is False

    s["theme"] = "dark"
    s["stt"]["model"] = "large-v3"
    s["stt"]["language"] = "HI"
    saved = client.put("/settings", json=s).json()
    assert saved["theme"] == "dark" and saved["stt"]["language"] == "hi"
    assert client.get("/settings").json() == saved

    bad = dict(saved, stt=dict(saved["stt"], model="huge"))
    assert client.put("/settings", json=bad).status_code == 422
    bad = dict(saved, ai=dict(saved["ai"], ollama={"baseUrl": "ftp://x", "model": ""}))
    assert client.put("/settings", json=bad).status_code == 422
    assert client.get("/settings").json() == saved


def test_cloud_consent_is_timestamped_by_server(client):
    s = client.get("/settings").json()
    s["privacy"]["cloudConsent"] = True
    s["privacy"]["cloudConsentAt"] = "1999-01-01"  # client can't forge
    on = client.put("/settings", json=s).json()["privacy"]
    assert on["cloudConsent"] and on["cloudConsentAt"].startswith("20")
    s = client.get("/settings").json()
    s["privacy"]["cloudConsent"] = False
    assert client.put("/settings", json=s).json()["privacy"]["cloudConsentAt"] is None


def test_sessions_crud_and_delete_all_cascades(client, ctx):
    a = client.post("/sessions", json={"kind": "live", "title": "Acme SWE"}).json()
    b = client.post("/sessions", json={"kind": "mock"}).json()
    with ctx.db.tx() as c:
        c.execute("INSERT INTO transcript_segments(session_id, source, text, start_ms, end_ms) "
                  "VALUES (?, 'system', 'Tell me about yourself', 0, 1500)", (a["id"],))
        c.execute("INSERT INTO answers(session_id, question, answer, provider, model) "
                  "VALUES (?, 'q', 'a', 'ollama', 'llama')", (a["id"],))
        c.execute("INSERT INTO mock_questions(session_id, ordinal, question) VALUES (?, 1, 'q')", (b["id"],))
        qid = c.execute("SELECT id FROM mock_questions").fetchone()[0]
        c.execute("INSERT INTO evaluations(session_id, question_id, score) VALUES (?, ?, 7.5)", (b["id"], qid))

    listed = client.get("/sessions").json()
    assert {x["id"] for x in listed} == {a["id"], b["id"]}
    got = client.get(f"/sessions/{a['id']}").json()
    assert got["segmentCount"] == 1 and got["answerCount"] == 1

    assert client.delete(f"/sessions/{a['id']}").status_code == 204
    assert client.get(f"/sessions/{a['id']}").status_code == 404
    assert ctx.db.query("SELECT COUNT(*) n FROM transcript_segments")[0]["n"] == 0

    assert client.delete("/sessions").status_code == 422  # confirm required
    assert client.delete("/sessions", params={"confirm": "nope"}).status_code == 400
    assert client.delete("/sessions", params={"confirm": "DELETE_ALL"}).json() == {"deleted": 1}
    for table in ("sessions", "mock_questions", "evaluations", "answers"):
        assert ctx.db.query(f"SELECT COUNT(*) n FROM {table}")[0]["n"] == 0
    assert client.get("/settings").status_code == 200  # settings survive


def test_providers_never_expose_keys(client, ctx):
    ctx.vault.set("openai", "sk-live-secret")
    body = client.get("/providers").json()
    assert "sk-live-secret" not in json.dumps(body)
    openai = next(p for p in body["providers"] if p["id"] == "openai")
    assert openai["hasKey"] is True and openai["isCloud"] is True
    assert "never sends raw audio" in body["disclosure"]


def test_websocket_auth_and_events(ctx):
    with TestClient(create_app(ctx)) as c:
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/ws?token=bad") as ws:
                ws.receive_json()
        with c.websocket_connect("/ws?token=test-token") as ws:
            assert ws.receive_json()["type"] == "hello"
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"
            s = c.get("/settings", headers={"Authorization": "Bearer test-token"}).json()
            c.put("/settings", json=s, headers={"Authorization": "Bearer test-token"})
            assert ws.receive_json()["type"] == "settings.updated"


def test_system_reports_speech_stack(client):
    body = client.get("/system").json()
    assert body["schemaVersion"] >= 1
    assert body["stt"]["models"] == ["tiny", "base", "small", "medium", "large-v3"]
    assert body["stt"]["probe"]["available"] is True, body["stt"]["probe"]
