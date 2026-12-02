import base64
import io
import zipfile

import numpy as np
import pytest

from app.audio_frames import encode_frame
from app.documents import DocumentError, extract_text

from .conftest import TOKEN, wait_for
from .test_segmenter_question import noise, speechlike

QUESTION = "Can you explain how Python's GIL affects multithreaded code?"


def stream_audio(client, source, audio, chunk_ms=100):
    n = 16 * chunk_ms
    with client.websocket_connect(f"/ws/audio?token={TOKEN}") as ws:
        for i, off in enumerate(range(0, len(audio), n)):
            ws.send_bytes(encode_frame(source, i, off * 1_000_000 // 16_000, audio[off:off + n]))


def test_audio_ws_rejects_bad_token(client):
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/audio?token=nope") as ws:
            ws.send_bytes(b"x")
            ws.receive_bytes()


def test_live_pipeline_end_to_end(client, ctx, fake_whisper, fake_ollama):
    fake_whisper.texts.append(QUESTION)
    st = client.post("/live/start", json={"title": "Acme", "sources": ["mic", "system"]}).json()
    sid = st["session"]["id"]
    assert st["session"]["status"] == "running" and st["session"]["interviewerSource"] == "system"

    # Interviewer speaks (system audio) then pauses.
    stream_audio(client, "system", np.concatenate([noise(600), speechlike(1800), noise(1500)]))

    state = wait_for(lambda: (s := client.get("/live/state").json())["answers"] and s["answers"][-1]["status"] == "done" and s)
    q = state["questions"][-1]
    assert q["isQuestion"] and q["text"] == QUESTION
    a = state["answers"][-1]
    assert a["question"] == QUESTION and a["text"] == fake_ollama.answer and a["provider"] == "ollama"
    assert a["firstTokenMs"] is not None and a["usage"]["outputTokens"] > 0

    # The prompt carried the question and the transcript; persisted to history.
    chat = [r for r in fake_ollama.requests if r["path"] == "/api/chat"][-1]["body"]
    assert QUESTION in chat["messages"][-1]["content"]
    detail = client.get(f"/sessions/{sid}/detail").json()
    assert detail["segments"][0]["speaker"] == "interviewer" and detail["segments"][0]["text"] == QUESTION
    assert detail["answers"][0]["answer"] == fake_ollama.answer

    # Variants on demand.
    short = client.post("/live/ask", json={"question": QUESTION, "style": "shorter"}).json()
    assert short["style"] == "short"  # legacy name still accepted
    wait_for(lambda: client.get("/live/state").json()["answers"][-1]["status"] == "done")
    last_chat = [r for r in fake_ollama.requests if r["path"] == "/api/chat"][-1]["body"]
    assert last_chat["options"]["num_predict"] == 140 and "2 sentences" in last_chat["messages"][0]["content"]

    stopped = client.post("/live/stop").json()
    assert stopped["session"]["status"] == "stopped"
    assert client.get(f"/sessions/{sid}").json()["endedAt"]


def test_live_ignores_statements_and_pause_stops_listening(client, fake_whisper):
    fake_whisper.texts.append("Great, so our team builds payments infrastructure.")
    client.post("/live/start", json={"sources": ["mic", "system"]})
    stream_audio(client, "system", np.concatenate([noise(600), speechlike(1500), noise(1500)]))
    state = wait_for(lambda: (s := client.get("/live/state").json())["questions"] and s)
    assert state["questions"][-1]["isQuestion"] is False and state["answers"] == []

    client.post("/live/pause", json={"paused": True})
    calls = fake_whisper.calls
    stream_audio(client, "system", np.concatenate([noise(600), speechlike(1500), noise(1500)]))
    import time
    time.sleep(0.5)
    assert fake_whisper.calls == calls  # nothing transcribed while paused


def test_live_answer_errors_are_reported(client, ctx, fake_ollama):
    s = client.get("/settings").json()
    s["ai"]["ollama"]["model"] = "not-pulled"
    client.put("/settings", json=s)
    client.post("/live/start", json={})
    client.post("/live/ask", json={"question": QUESTION})
    a = wait_for(lambda: (x := client.get("/live/state").json()["answers"][-1])["status"] == "error" and x)
    assert a["error"]["kind"] == "model" and "ollama pull not-pulled" in a["error"]["message"]


def test_private_mode_keeps_nothing(client, fake_whisper):
    s = client.get("/settings").json()
    s["privacy"]["storeSessionsLocally"] = False
    client.put("/settings", json=s)
    fake_whisper.texts.append(QUESTION)
    client.post("/live/start", json={})
    stream_audio(client, "system", np.concatenate([noise(600), speechlike(1500), noise(1500)]))
    wait_for(lambda: (x := client.get("/live/state").json()["answers"]) and x[-1]["status"] == "done")
    client.post("/live/stop")
    assert client.get("/sessions").json() == []


# ── mock interviews ──────────────────────────────────────────────────────────

def test_mock_interview_full_flow(client):
    opts = client.get("/mock/options").json()
    assert len(opts["categories"]) == 21 and "Resume Deep Dive" in opts["categories"] and "Django REST Framework" in opts["categories"]
    assert opts["difficulties"] == ["Beginner", "Intermediate", "Advanced", "Expert"]

    iv = client.post("/mock/start", json={"category": "Python", "difficulty": "Advanced", "durationMin": 12}).json()
    assert iv["plannedCount"] == 3 and iv["current"]["ordinal"] == 1
    q1 = iv["current"]

    r = client.post(f"/mock/{iv['id']}/answer", json={"questionId": q1["id"], "answer": "A good answer about the GIL.", "mode": "voice"}).json()
    e = r["evaluation"]
    assert e["score"] == 8 and set(e["criteria"]) == {
        "technicalCorrectness", "conceptUnderstanding", "explanationQuality", "practicalExperience",
        "problemSolving", "communicationClarity", "completeness"}
    assert r["next"]["isFollowUp"] and r["next"]["question"] == "Can you give a concrete example?"

    # Follow-ups don't get follow-ups.
    r = client.post(f"/mock/{iv['id']}/answer", json={"questionId": r["next"]["id"], "answer": "umm not sure"}).json()
    assert r["evaluation"]["score"] == 4 and r["evaluation"]["followUpQuestion"] is None
    assert r["evaluation"]["missingPoints"] == ["point b"]
    assert not r["next"]["isFollowUp"] and r["next"]["question"].startswith("Question 2")

    r = client.post(f"/mock/{iv['id']}/answer", json={"questionId": r["next"]["id"], "skip": True}).json()
    assert r["evaluation"] is None and r["next"]["question"].startswith("Question 3")
    q3 = r["next"]
    assert client.post(f"/mock/{iv['id']}/answer", json={"questionId": q3["id"], "answer": "again"}).status_code == 200
    assert client.post(f"/mock/{iv['id']}/answer", json={"questionId": q3["id"], "answer": "again"}).status_code == 409

    rep = client.post(f"/mock/{iv['id']}/finish").json()["report"]
    assert rep["overallScore"] == round((8 + 4 + 4) / 3, 1)
    assert rep["answered"] == 3 and rep["skipped"] == 1 and rep["asked"] == 5
    # Topic 1 = Q1 (8) + its follow-up (4) + Q3 (4); Topic 2 (Q2) was skipped, so it has no score.
    assert rep["topics"] == [{"topic": "Topic 1", "score": 5.3}]
    assert rep["strongestTopics"] == [] and rep["weakestTopics"] == ["Topic 1"]
    assert rep["studyPlan"][0]["topic"] == "Topic 2"
    assert "not measured" in rep["measurementNote"]
    assert client.get(f"/sessions/{iv['id']}/detail").json()["mock"]["finished"] is True


def test_mock_validation_and_consent(client):
    assert client.post("/mock/start", json={"category": "Cooking"}).status_code == 422
    assert client.post("/mock/start", json={"category": "SQL", "difficulty": "Godlike"}).status_code == 422
    s = client.get("/settings").json()
    s["ai"]["provider"] = "openai"
    s["ai"]["openai"]["model"] = "gpt-test"
    client.put("/settings", json=s)
    r = client.post("/mock/start", json={"category": "SQL"})
    assert r.status_code == 403 and r.json()["detail"]["kind"] == "consent"


def test_custom_topic_reaches_prompt(client, fake_ollama):
    client.post("/mock/start", json={"category": "Custom Interview", "customTopic": "Kafka internals", "durationMin": 5})
    plan_req = [r for r in fake_ollama.requests if r["path"] == "/api/chat"][-1]["body"]
    assert "Kafka internals" in plan_req["messages"][-1]["content"]


# ── contexts & documents ─────────────────────────────────────────────────────

def _docx(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                   f'<w:p><w:r><w:t>{text}</w:t></w:r></w:p><w:p><w:r><w:t>Python, Django</w:t></w:r></w:p></w:body></w:document>')
    return buf.getvalue()


def _pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    return out


def test_extracts_resume_text():
    assert "Senior Engineer" in extract_text("cv.docx", _docx("Senior Engineer at Acme"))
    assert "Jane Doe Resume" in extract_text("cv.pdf", _pdf("Jane Doe Resume"))
    assert extract_text("cv.txt", b"plain text cv") == "plain text cv"
    with pytest.raises(DocumentError):
        extract_text("cv.exe", b"MZ")
    with pytest.raises(DocumentError):
        extract_text("empty.txt", b"   ")


def test_contexts_crud_and_resume_used_in_prompts(client, fake_ollama):
    c = client.post("/contexts", json={"name": "Acme backend", "role": "Backend Engineer", "company": "Acme",
                                       "jobDescription": "Django, Postgres, Redis"}).json()
    up = client.put(f"/contexts/{c['id']}/resume", json={"filename": "cv.docx", "dataBase64": base64.b64encode(_docx("Built billing at Initech")).decode()})
    assert up.status_code == 200 and "Built billing at Initech" in up.json()["resumeText"]
    bad = client.put(f"/contexts/{c['id']}/resume", json={"filename": "x.exe", "dataBase64": base64.b64encode(b"MZ").decode()})
    assert bad.status_code == 422
    assert [x["name"] for x in client.get("/contexts").json()] == ["Acme backend"]

    client.post("/mock/start", json={"category": "Django", "contextId": c["id"], "durationMin": 5})
    plan_req = [r for r in fake_ollama.requests if r["path"] == "/api/chat"][-1]["body"]
    content = plan_req["messages"][-1]["content"]
    assert "Built billing at Initech" in content and "Django, Postgres, Redis" in content

    assert client.delete(f"/contexts/{c['id']}").status_code == 204
    assert client.get("/contexts").json() == []


def test_provider_test_endpoint(client, fake_ollama):
    r = client.post("/providers/ollama/test").json()
    assert r["ok"] is True and r["models"] == ["llama3.2:3b"]
    fake_ollama.down = True
    r = client.post("/providers/ollama/test").json()
    assert r["ok"] is False and r["error"]["kind"] == "connection"
    assert client.get("/providers/openai/models").status_code == 401  # no key
