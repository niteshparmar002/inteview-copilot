"""Upgrade QA: data written by older versions must open, migrate and keep
every row; data from a newer version must be refused without being touched."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app import db as dbmod
from app.api import create_app
from app.db import Database, MigrationError, NewerSchemaError
from app.main import build_context
from app.settings import Settings, SettingsRepo

from .conftest import TOKEN


def make_db(path, version: int) -> sqlite3.Connection:
    """A database exactly as release `version` of the schema left it."""
    path.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path / dbmod.DB_FILE)
    for v, sql in enumerate(dbmod.MIGRATIONS[:version], start=1):
        c.executescript(f"BEGIN;\n{sql}\nPRAGMA user_version={v};\nCOMMIT;")
    return c


def seed_v1(c: sqlite3.Connection) -> None:
    c.executescript("""
        INSERT INTO settings(key, value) VALUES ('app', '{"schemaVersion": 1, "theme": "light",
            "audio": {"captureSystemAudio": false, "inputDeviceId": "mic-7"}, "privacy": {"cloudConsent": false}}');
        INSERT INTO sessions(id, kind, title, language) VALUES ('s-live', 'live', 'Acme onsite', 'en'), ('s-mock', 'mock', 'Python', NULL);
        INSERT INTO transcript_segments(session_id, source, speaker, text, start_ms, end_ms)
            VALUES ('s-live', 'system', 'interviewer', 'Tell me about yourself', 0, 1800);
        INSERT INTO answers(session_id, question, answer, provider, model) VALUES ('s-live', 'q', 'a', 'ollama', 'llama3');
        INSERT INTO mock_questions(session_id, ordinal, question) VALUES ('s-mock', 1, 'What is the GIL?');
        INSERT INTO evaluations(session_id, question_id, score) VALUES ('s-mock', 1, 7.5);
    """)
    c.commit()


def test_v1_database_upgrades_with_all_data(tmp_path):
    c = make_db(tmp_path, 1)
    seed_v1(c)
    c.close()
    ctx = build_context(tmp_path, TOKEN)
    assert ctx.db.schema_version == len(dbmod.MIGRATIONS)
    with TestClient(create_app(ctx)) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        sessions = {s["id"]: s for s in client.get("/sessions").json()}
        assert sessions["s-live"]["segmentCount"] == 1 and sessions["s-live"]["answerCount"] == 1
        detail = client.get("/sessions/s-live/detail").json()
        assert detail["segments"][0]["text"] == "Tell me about yourself"
        assert detail["answers"][0]["style"] == "normal"  # column added in v2 gets its default
        s = client.get("/settings").json()
        # Old settings keep their values; newer fields get defaults.
        assert s["theme"] == "light" and s["audio"]["captureMode"] == "mic" and s["audio"]["inputDeviceId"] == "mic-7"
        assert s["ai"]["temperature"] == 0.4 and s["ai"]["timeoutS"] == 60
        assert s["privacy"]["resumeCloudConsent"] is False
        assert client.get("/contexts").json() == []  # v2 table exists
        mock = client.get("/mock/s-mock").json()
        assert mock["questions"][0]["question"] == "What is the GIL?"
    ctx.db.close()


def test_v2_context_gets_resume_profile_after_upgrade(tmp_path):
    c = make_db(tmp_path, 2)
    c.execute("INSERT INTO contexts(id, name, resume_text) VALUES ('c1', 'Acme', ?)",
              ("Jane Doe\nEXPERIENCE\nEngineer, Globex\n2019 - 2023\n- Built React dashboards",))
    c.commit()
    c.close()
    ctx = build_context(tmp_path, TOKEN)
    got = ctx.contexts.get("c1")
    assert got.resume_profile is not None and got.resume_profile.experience[0].company == "Globex"
    ctx.db.close()


def test_upgrade_is_idempotent(tmp_path):
    Database(tmp_path).close()
    d = Database(tmp_path)
    assert d.schema_version == len(dbmod.MIGRATIONS)
    d.migrate()  # running again changes nothing
    assert d.schema_version == len(dbmod.MIGRATIONS)
    d.close()


def test_failed_migration_leaves_the_database_unchanged_and_unlocked(tmp_path, monkeypatch):
    d = Database(tmp_path)
    with d.tx() as c:
        c.execute("INSERT INTO sessions(id, kind) VALUES ('keep', 'live')")
    d.close()
    monkeypatch.setattr(dbmod, "MIGRATIONS", [*dbmod.MIGRATIONS, "CREATE TABLE half(x); INSERT INTO missing VALUES (1);"])
    with pytest.raises(MigrationError, match=f"left unchanged at v{len(dbmod.MIGRATIONS) - 1}"):
        Database(tmp_path)
    raw = sqlite3.connect(tmp_path / dbmod.DB_FILE, timeout=0.5)
    assert raw.execute("PRAGMA user_version").fetchone()[0] == len(dbmod.MIGRATIONS) - 1
    assert raw.execute("SELECT name FROM sqlite_master WHERE name = 'half'").fetchone() is None
    raw.execute("INSERT INTO sessions(id, kind) VALUES ('writable', 'live')")  # not left locked
    raw.commit()
    assert {r[0] for r in raw.execute("SELECT id FROM sessions")} == {"keep", "writable"}


def test_database_from_a_newer_version_is_refused_untouched(tmp_path):
    c = make_db(tmp_path, len(dbmod.MIGRATIONS))
    c.execute(f"PRAGMA user_version={len(dbmod.MIGRATIONS) + 2}")
    c.execute("INSERT INTO sessions(id, kind) VALUES ('future', 'live')")
    c.commit()
    c.close()
    before = (tmp_path / dbmod.DB_FILE).read_bytes()
    with pytest.raises(NewerSchemaError, match="newer version"):
        Database(tmp_path)
    assert (tmp_path / dbmod.DB_FILE).read_bytes() == before


def test_settings_from_every_older_shape_load(tmp_path):
    repo = SettingsRepo(Database(tmp_path))
    shapes = [
        {},  # empty document
        {"schemaVersion": 1, "theme": "dark"},  # rev 1
        {"audio": {"captureSystemAudio": True}},  # rev 2 audio
        {"ai": {"provider": "openai", "openai": {"model": "gpt-4.1"}}},  # before temperature / timeout / retries
        {"privacy": {"cloudConsent": True}},  # before resume consent
        {"theme": "dark", "someFutureSetting": {"x": 1}, "ai": {"futureKnob": 3}},  # written by a newer version
    ]
    for shape in shapes:
        with repo.db.tx() as c:
            c.execute("INSERT INTO settings(key, value) VALUES ('app', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                      (json.dumps(shape),))
        s = repo.get()
        assert isinstance(s, Settings), shape
        assert s.ai.max_retries == 2 and s.privacy.resume_cloud_consent is False
    with repo.db.tx() as c:
        c.execute("UPDATE settings SET value = 'not json' WHERE key = 'app'")
    assert repo.get() == Settings()  # corrupt row falls back to defaults instead of blocking startup


def test_backend_exits_cleanly_with_a_readable_error_on_newer_data(tmp_path, monkeypatch, capsys):
    c = make_db(tmp_path, len(dbmod.MIGRATIONS))
    c.execute(f"PRAGMA user_version={len(dbmod.MIGRATIONS) + 1}")
    c.commit()
    c.close()
    from app import main
    monkeypatch.setenv("IC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("IC_TOKEN", "t")
    with pytest.raises(SystemExit) as e:
        main.main()
    assert e.value.code == 3
    err = capsys.readouterr().err.strip().splitlines()
    assert err[-1].startswith("ERROR This data was created by a newer version") and "Traceback" not in "\n".join(err)


def test_old_mock_session_is_viewable_but_not_continued(tmp_path):
    c = make_db(tmp_path, 1)
    seed_v1(c)
    c.close()
    ctx = build_context(tmp_path, TOKEN)
    with TestClient(create_app(ctx)) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        m = client.get("/mock/s-mock").json()
        assert m["finished"] is True and m["current"] is None and m["config"]["category"] == "Python"
        assert client.get("/sessions/s-mock/detail").status_code == 200
        r = client.post("/mock/s-mock/answer", json={"questionId": 1, "answer": "x"})
        assert r.status_code == 409 and "older version" in r.json()["detail"]
        assert client.post("/mock/s-mock/finish").status_code == 200
    ctx.db.close()
