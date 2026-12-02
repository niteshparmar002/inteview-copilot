import json

import pytest

from app.db import MIGRATIONS, Database
from app.main import handle_control
from app.privacy import ConsentRequired, assert_may_send, is_local_url
from app.settings import Settings, SettingsRepo


def test_migrations_are_idempotent(tmp_path):
    db = Database(tmp_path)
    assert db.schema_version == len(MIGRATIONS)
    db.close()
    db = Database(tmp_path)  # reopen: no re-run
    assert db.schema_version == len(MIGRATIONS)
    assert db.query("PRAGMA foreign_keys")[0][0] == 1
    db.close()


def test_partial_and_unknown_settings_load():
    s = Settings.model_validate({"theme": "light", "futureThing": 1, "stt": {"model": "base"}})
    assert s.theme == "light" and s.stt.model.value == "base" and s.stt.language is None


def test_corrupt_settings_row_falls_back(tmp_path):
    db = Database(tmp_path)
    with db.tx() as c:
        c.execute("INSERT INTO settings(key, value) VALUES ('app', '{broken')")
    assert SettingsRepo(db).get() == Settings()
    db.close()


def test_legacy_rust_settings_import(tmp_path):
    legacy = tmp_path / "settings.json"
    legacy.write_text(json.dumps({"schemaVersion": 1, "theme": "dark",
                                  "audio": {"inputDeviceId": "coreaudio:Mic"},
                                  "ai": {"provider": "anthropic", "model": "x"},
                                  "privacy": {"storeSessionsLocally": False, "telemetryEnabled": False}}))
    db = Database(tmp_path / "data")
    repo = SettingsRepo(db)
    assert repo.import_legacy_json(legacy) is True
    s = repo.get()
    assert s.theme == "dark" and s.audio.input_device_id == "coreaudio:Mic"
    assert s.privacy.store_sessions_locally is False
    assert s.ai.provider == "ollama"  # unsupported legacy provider dropped
    assert not legacy.exists() and (tmp_path / "settings.json.migrated").exists()
    assert repo.import_legacy_json(legacy) is False
    db.close()


@pytest.mark.parametrize("url,local", [
    ("http://127.0.0.1:11434", True), ("http://localhost:11434", True), ("http://[::1]:11434", True),
    ("http://192.168.1.20:11434", False), ("https://ollama.example.com", False),
])
def test_is_local_url(url, local):
    assert is_local_url(url) is local


def test_consent_gate():
    s = Settings()
    assert_may_send(s, "ollama")  # local by default
    with pytest.raises(ConsentRequired):
        assert_may_send(s, "openai")
    s.ai.ollama.base_url = "http://10.0.0.5:11434"
    with pytest.raises(ConsentRequired):
        assert_may_send(s, "ollama")
    s.privacy.cloud_consent = True
    assert_may_send(s, "openai")
    assert_may_send(s, "ollama")


def test_control_channel_secrets(ctx):
    handle_control('{"type":"secret","provider":"openai","value":"sk-1"}', ctx)
    assert ctx.vault.get("openai") == "sk-1"
    assert "sk-1" not in repr(ctx.vault)
    handle_control('{"type":"secret","provider":"openai","value":null}', ctx)
    assert not ctx.vault.has("openai")
    handle_control("not json", ctx)  # ignored, no crash


def test_audio_settings_defaults_and_legacy_migration():
    a = Settings().audio
    assert (a.capture_mode, a.chunk_ms, a.system_device_id) == ("both", 100, None)
    s = Settings.model_validate({"audio": {"captureSystemAudio": False, "inputDeviceId": "coreaudio:Mic"}})
    assert s.audio.capture_mode == "mic" and s.audio.input_device_id == "coreaudio:Mic"
    assert Settings.model_validate({"audio": {"captureSystemAudio": True}}).audio.capture_mode == "both"


@pytest.mark.parametrize("chunk", [5, 5000])
def test_chunk_duration_bounds(chunk):
    with pytest.raises(Exception):
        Settings.model_validate({"audio": {"chunkMs": chunk}})
