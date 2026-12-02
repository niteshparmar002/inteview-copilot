"""Resume context: local extraction, editing, prompt use, and resume consent."""

import base64
import json

from app.resume.models import ResumeProfile
from app.resume.parser import parse_resume, redact_contact
from app.resume.render import render_profile

from .conftest import wait_for

RESUME = """Priya Sharma
Senior Backend Engineer
priya.sharma@example.com | +91 98765 43210 | linkedin.com/in/priya | github.com/priya

SUMMARY
Backend engineer with 6 years building payment and billing systems in Python and Go.

EXPERIENCE
Senior Software Engineer | Razorpay | Bengaluru
Jan 2021 – Present
• Led the migration of the settlements service from a Django monolith to Go microservices,
  cutting p99 latency from 900 ms to 120 ms.
• Designed an idempotent webhook delivery pipeline on Kafka handling 40M events/day.

Software Engineer, Initech
06/2018 - 12/2020
- Built the billing engine in Django and PostgreSQL.
- Introduced Redis caching for invoice rendering.

PROJECTS
Interview Copilot | Tauri, React, Python
Desktop assistant that transcribes interviews locally with faster-whisper.
- Streamed answers over WebSockets with under 1 s first-token latency.

Ledger Lint (Rust, SQLite)
- Static checks for double-entry ledgers.

TECHNICAL SKILLS
Languages: Python, Go, TypeScript, SQL
Infra: AWS, Docker, Kubernetes, Terraform

EDUCATION
B.Tech in Computer Science — IIT Delhi — 2018

CERTIFICATIONS
AWS Certified Solutions Architect – Associate

AWARDS
Hackathon winner, PyCon India 2019
"""
CONTACT = ("priya.sharma@example.com", "98765", "linkedin.com", "github.com/priya")


# ── local extraction ─────────────────────────────────────────────────────────

def test_parser_structures_a_typical_resume():
    p = parse_resume(RESUME)
    assert p.name == "Priya Sharma" and p.headline == "Senior Backend Engineer"
    assert p.summary.startswith("Backend engineer with 6 years")
    assert [(e.title, e.company, e.start, e.end) for e in p.experience] == [
        ("Senior Software Engineer", "Razorpay", "Jan 2021", "Present"),
        ("Software Engineer", "Initech", "06/2018", "12/2020"),
    ]
    # Wrapped PDF lines are joined back into one bullet.
    assert p.experience[0].highlights[0].endswith("cutting p99 latency from 900 ms to 120 ms")
    assert [pr.name for pr in p.projects] == ["Interview Copilot", "Ledger Lint"]
    assert p.projects[0].technologies[:3] == ["Tauri", "React", "Python"]
    assert p.projects[0].description.startswith("Desktop assistant")
    assert p.projects[1].technologies == ["Rust", "SQLite"]
    assert {"Python", "Go", "Terraform", "Kafka", "PostgreSQL"} <= set(p.skills)
    assert [(e.degree, e.institution, e.year) for e in p.education] == [("B.Tech in Computer Science", "IIT Delhi", "2018")]
    assert p.certifications == ["AWS Certified Solutions Architect – Associate"]
    assert "Hackathon winner" in p.additional


def test_parser_never_copies_contact_details():
    blob = json.dumps(parse_resume(RESUME).model_dump())
    for c in CONTACT:
        assert c not in blob


def test_parser_handles_unstructured_text_and_sentences_as_names():
    p = parse_resume("Built billing at Initech\nPython, Django")
    assert p.name == "" and not p.is_substantial()
    assert {"Python", "Django"} <= set(p.skills)


def test_date_lines_are_not_mistaken_for_phone_numbers():
    p = parse_resume("Education\nStanford University\nM.S. Computer Science\n2020 - 2022\n"
                     "B.S. Computer Science, State University, 2019")
    assert [(e.degree, e.institution, e.year) for e in p.education] == [
        ("M.S. Computer Science", "Stanford University", "2022"),
        ("B.S. Computer Science", "State University", "2019"),
    ]
    assert redact_contact("06/2018 - 12/2020") == "06/2018 - 12/2020"


def test_redact_contact():
    out = redact_contact("Mail a.b@x.io, call +1 (415) 555-0100, see https://github.com/x. Since 2019 at Acme.")
    assert "a.b@x.io" not in out and "555-0100" not in out and "github.com" not in out
    assert "2019" in out and "Acme" in out


def test_render_puts_the_relevant_project_first_and_omits_identity():
    p = parse_resume(RESUME)
    text, focus = render_profile(p, "Can you walk me through how you built Interview Copilot?")
    assert focus == ["Interview Copilot"]
    assert text.index("Most relevant") < text.index("Interview Copilot") < text.index("Other experience")
    assert "Priya" not in text and not any(c in text for c in CONTACT)
    # A technology question pulls in the roles that used it.
    _, focus = render_profile(p, "How have you used Kafka in production?")
    assert focus[0].startswith("Senior Software Engineer at Razorpay")


# ── service via the API ─────────────────────────────────────────────────────

def _context_with_resume(client, text=RESUME):
    c = client.post("/contexts", json={"name": "Acme", "role": "Backend Engineer", "company": "Acme"}).json()
    r = client.put(f"/contexts/{c['id']}/resume", json={"filename": "cv.txt", "dataBase64": base64.b64encode(text.encode()).decode()})
    assert r.status_code == 200
    return r.json()


def test_upload_extracts_profile_and_user_can_edit_it(client):
    c = _context_with_resume(client)
    prof = c["resumeProfile"]
    assert c["resumeProfileEdited"] is False and prof["projects"][0]["name"] == "Interview Copilot"

    prof["projects"][0]["name"] = "  Interview Copilot (desktop)  "
    prof["skills"] += ["Go", "  ", "Elixir"]
    prof["experience"].append({"title": "", "company": "", "highlights": [""]})  # blank row dropped
    saved = client.put(f"/contexts/{c['id']}/resume/profile", json=prof).json()
    assert saved["resumeProfileEdited"] is True
    assert saved["resumeProfile"]["projects"][0]["name"] == "Interview Copilot (desktop)"
    assert saved["resumeProfile"]["skills"].count("Go") == 1 and "Elixir" in saved["resumeProfile"]["skills"]
    assert len(saved["resumeProfile"]["experience"]) == 2
    assert client.get("/contexts").json()[0]["resumeProfile"] == saved["resumeProfile"]  # persisted

    # Editing the raw text without re-extracting keeps the user's edits.
    kept = client.put(f"/contexts/{c['id']}/resume/text", json={"text": RESUME + "\nExtra line", "reparse": False}).json()
    assert kept["resumeText"].endswith("Extra line") and kept["resumeProfileEdited"] is True
    # Re-extract discards edits.
    fresh = client.post(f"/contexts/{c['id']}/resume/reparse").json()
    assert fresh["resumeProfileEdited"] is False and fresh["resumeProfile"]["projects"][0]["name"] == "Interview Copilot"

    assert client.put(f"/contexts/{c['id']}/resume/profile", json={"skills": ["x"] * 151}).status_code == 422
    cleared = client.delete(f"/contexts/{c['id']}/resume").json()
    assert cleared["resumeText"] == "" and cleared["resumeProfile"] is None
    assert client.post(f"/contexts/{c['id']}/resume/reparse").status_code == 409
    assert client.put("/contexts/nope/resume/profile", json={}).status_code == 404


def test_pasted_text_creates_a_resume(client):
    c = client.post("/contexts", json={"name": "Paste"}).json()
    r = client.put(f"/contexts/{c['id']}/resume/text", json={"text": RESUME}).json()
    assert r["resumeFilename"] == "Pasted text" and r["resumeProfile"]["experience"]


def test_contexts_saved_before_profiles_existed_are_extracted_on_read(client, ctx):
    c = client.post("/contexts", json={"name": "Old"}).json()
    with ctx.db.tx() as db:
        db.execute("UPDATE contexts SET resume_text=?, resume_profile=NULL WHERE id=?", (RESUME, c["id"]))
    got = client.get("/contexts").json()[0]
    assert got["resumeProfile"]["experience"][0]["company"] == "Razorpay"


def test_prepare_answer_and_resume_questions(client, fake_ollama):
    c = _context_with_resume(client)
    r = client.post(f"/contexts/{c['id']}/resume/prepare", json={"kind": "project", "target": "Interview Copilot"}).json()
    assert r["answer"].startswith("I built") and r["gaps"] == ["usage numbers"] and r["basedOn"] == ["Interview Copilot"]
    sent = [x for x in fake_ollama.requests if x["path"] == "/api/chat"][-1]["body"]["messages"]
    assert "Interview Copilot" in sent[-1]["content"] and "never invent" in sent[0]["content"].lower()
    assert "Priya" not in json.dumps(sent)

    q = client.post(f"/contexts/{c['id']}/resume/questions", json={"count": 4}).json()
    assert len(q["questions"]) == 4 and q["questions"][0]["about"] == "Interview Copilot"

    empty = client.post("/contexts", json={"name": "No CV"}).json()
    assert client.post(f"/contexts/{empty['id']}/resume/questions", json={}).status_code == 409
    assert client.post("/contexts/missing/resume/prepare", json={"kind": "introduction"}).status_code == 404
    assert client.post(f"/contexts/{c['id']}/resume/prepare", json={"kind": "nonsense"}).status_code == 422


def test_resume_deep_dive_mock_uses_the_resume(client, fake_ollama):
    c = _context_with_resume(client)
    r = client.post("/mock/start", json={"category": "Resume Deep Dive", "contextId": c["id"], "durationMin": 5})
    assert r.status_code == 200
    plan = [x for x in fake_ollama.requests if x["path"] == "/api/chat"][-1]["body"]["messages"][-1]["content"]
    assert "specific in the candidate's resume" in plan and "Interview Copilot" in plan
    assert client.post("/mock/start", json={"category": "Resume Deep Dive", "durationMin": 5}).status_code == 400


# ── consent ─────────────────────────────────────────────────────────────────

def _use_cloud(client, cloud=True, resume=False):
    s = client.get("/settings").json()
    s["ai"]["ollama"]["baseUrl"] = "http://ollama.example.com:11434"  # remote = off this machine
    s["privacy"]["cloudConsent"] = cloud
    s["privacy"]["resumeCloudConsent"] = resume
    return client.put("/settings", json=s).json()


def test_resume_needs_its_own_consent_for_cloud_providers(client, fake_ollama):
    c = _context_with_resume(client)
    s = _use_cloud(client, cloud=True, resume=False)
    assert s["privacy"]["resumeCloudConsent"] is False
    prov = client.get("/providers").json()
    assert prov["resumeAllowed"] is False and "never included" in prov["resumeDisclosure"]

    # Live answers still work, but without the resume.
    client.post("/live/start", json={"contextId": c["id"], "sources": ["mic"]})
    client.post("/live/ask", json={"question": "Walk me through Interview Copilot."})
    a = wait_for(lambda: (x := client.get("/live/state").json()["answers"][-1])["status"] == "done" and x)
    assert a["resume"] == "withheld"
    prompt = [x for x in fake_ollama.requests if x["path"] == "/api/chat"][-1]["body"]["messages"][-1]["content"]
    assert "not shared with you" in prompt and "Razorpay" not in prompt and "Interview Copilot" in prompt  # (from the question)
    assert "Desktop assistant" not in prompt

    # Resume-only tools refuse instead of sending a hollow prompt.
    n = len(fake_ollama.requests)
    r = client.post(f"/contexts/{c['id']}/resume/prepare", json={"kind": "introduction"})
    assert r.status_code == 403 and "resume consent" in r.json()["detail"]["message"]
    assert client.post("/mock/start", json={"category": "Resume Deep Dive", "contextId": c["id"]}).status_code == 403
    assert len(fake_ollama.requests) == n  # nothing was sent

    # With resume consent, the relevant resume details go along (still no identity).
    s = _use_cloud(client, cloud=True, resume=True)
    assert s["privacy"]["resumeCloudConsentAt"].startswith("20")
    client.post("/live/ask", json={"question": "Walk me through Interview Copilot.", "regenerate": True})
    a = wait_for(lambda: (x := client.get("/live/state").json()["answers"][-1])["status"] == "done" and x["resume"] == "used" and x)
    assert a["resumeFocus"] == ["Interview Copilot"]
    prompt = [x for x in fake_ollama.requests if x["path"] == "/api/chat"][-1]["body"]["messages"][-1]["content"]
    assert "Desktop assistant" in prompt and "Priya" not in prompt and "example.com" not in prompt
    client.post("/live/stop")

    # Withdrawing cloud consent withdraws resume consent too.
    s = _use_cloud(client, cloud=False, resume=True)
    assert s["privacy"]["resumeCloudConsent"] is False and s["privacy"]["resumeCloudConsentAt"] is None


def test_local_provider_gets_resume_without_any_consent(client, fake_ollama):
    c = _context_with_resume(client)
    assert client.get("/providers").json()["resumeAllowed"] is True
    r = client.post(f"/contexts/{c['id']}/resume/prepare", json={"kind": "technology", "target": "Kafka"})
    assert r.status_code == 200 and r.json()["basedOn"][0].startswith("Senior Software Engineer at Razorpay")


def test_profile_model_bounds():
    assert ResumeProfile().is_empty()
