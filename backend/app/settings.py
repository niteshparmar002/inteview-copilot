"""User settings, stored as one JSON document in the `settings` table.

Every field has a default, unknown fields are ignored, and partial/older
documents load cleanly — so adding settings never breaks existing installs.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

from .db import Database

log = logging.getLogger(__name__)
SCHEMA_VERSION = 1
_KEY = "app"


class Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")


class WhisperModel(str, Enum):
    tiny = "tiny"
    base = "base"
    small = "small"
    medium = "medium"
    large_v3 = "large-v3"


class AudioSettings(Model):
    # "mic" = microphone only, "system" = system audio only, "both" = separate streams.
    capture_mode: Literal["mic", "system", "both"] = "both"
    # None = follow the OS default device.
    input_device_id: str | None = None
    system_device_id: str | None = None
    # Duration of each 16 kHz PCM16 chunk sent to transcription.
    chunk_ms: int = Field(default=100, ge=20, le=2000)

    @model_validator(mode="before")
    @classmethod
    def _legacy(cls, data):
        # Rev-2 stored `captureSystemAudio: bool`.
        if isinstance(data, dict) and "captureSystemAudio" in data and "captureMode" not in data:
            data = dict(data)
            data["captureMode"] = "both" if data.pop("captureSystemAudio") else "mic"
        return data


class SttSettings(Model):
    model: WhisperModel = WhisperModel.small
    # None = automatic language detection. Never default to English.
    language: str | None = None
    device: Literal["auto", "cpu", "cuda"] = "auto"
    compute_type: Literal["auto", "int8", "int8_float16", "float16", "float32"] = "auto"

    @field_validator("language")
    @classmethod
    def _lang(cls, v: str | None) -> str | None:
        if v is None or v.strip() == "":
            return None
        v = v.strip().lower()
        if not (2 <= len(v) <= 8 and v.replace("-", "").isalpha()):
            raise ValueError("language must be an ISO code like 'en', 'hi', 'pt' or empty for auto")
        return v


class OllamaSettings(Model):
    base_url: str = "http://127.0.0.1:11434"
    model: str = ""

    @field_validator("base_url")
    @classmethod
    def _url(cls, v: str) -> str:
        u = urlparse(v.strip())
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("Ollama URL must look like http://127.0.0.1:11434")
        return v.strip().rstrip("/")


class OpenAISettings(Model):
    model: str = ""


class AiSettings(Model):
    provider: Literal["ollama", "openai"] = "ollama"
    # Sampling temperature for answers, where the model supports it (structured output is capped at 0.3).
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    # Max seconds to wait for a connection or for the next bytes of a response.
    timeout_s: int = Field(default=60, ge=5, le=600)
    # Extra attempts after a transient failure (connection, timeout, rate limit, 5xx).
    max_retries: int = Field(default=2, ge=0, le=5)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    openai: OpenAISettings = Field(default_factory=OpenAISettings)


class PrivacySettings(Model):
    store_sessions_locally: bool = True
    # Explicit opt-in before ANY interview content leaves this machine.
    cloud_consent: bool = False
    cloud_consent_at: str | None = None
    # A second, separate opt-in for the resume (personal data). Only meaningful
    # together with `cloud_consent`; withdrawing that withdraws this too.
    resume_cloud_consent: bool = False
    resume_cloud_consent_at: str | None = None
    telemetry_enabled: bool = False


class Settings(Model):
    schema_version: int = SCHEMA_VERSION
    theme: Literal["system", "light", "dark"] = "dark"  # dark-first design
    audio: AudioSettings = Field(default_factory=AudioSettings)
    stt: SttSettings = Field(default_factory=SttSettings)
    ai: AiSettings = Field(default_factory=AiSettings)
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)

    def dump(self) -> dict:
        return self.model_dump(mode="json", by_alias=True)


class SettingsRepo:
    def __init__(self, db: Database):
        self.db = db

    def get(self) -> Settings:
        rows = self.db.query("SELECT value FROM settings WHERE key = ?", (_KEY,))
        if not rows:
            return Settings()
        try:
            return Settings.model_validate(json.loads(rows[0]["value"]))
        except Exception:  # corrupt row: never block startup
            log.exception("stored settings invalid; using defaults")
            return Settings()

    def save(self, new: Settings) -> Settings:
        old = self.get()
        new.schema_version = SCHEMA_VERSION
        # Stamp consent time server-side; clear it when consent is withdrawn.
        if new.privacy.cloud_consent and not old.privacy.cloud_consent:
            new.privacy.cloud_consent_at = datetime.now(UTC).isoformat()
        elif not new.privacy.cloud_consent:
            new.privacy.cloud_consent_at = None
        else:
            new.privacy.cloud_consent_at = old.privacy.cloud_consent_at
        if not new.privacy.cloud_consent:
            new.privacy.resume_cloud_consent = False
        if new.privacy.resume_cloud_consent and not old.privacy.resume_cloud_consent:
            new.privacy.resume_cloud_consent_at = datetime.now(UTC).isoformat()
        elif not new.privacy.resume_cloud_consent:
            new.privacy.resume_cloud_consent_at = None
        else:
            new.privacy.resume_cloud_consent_at = old.privacy.resume_cloud_consent_at
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')",
                (_KEY, json.dumps(new.dump())),
            )
        return new

    def import_legacy_json(self, path: Path) -> bool:
        """One-time migration of the Phase-1 Rust `settings.json`."""
        if not path.is_file() or self.db.query("SELECT 1 FROM settings WHERE key = ?", (_KEY,)):
            return False
        try:
            legacy = json.loads(path.read_text("utf-8"))
            s = Settings()
            if legacy.get("theme") in ("system", "light", "dark"):
                s.theme = legacy["theme"]
            s.audio.input_device_id = (legacy.get("audio") or {}).get("inputDeviceId")
            priv = legacy.get("privacy") or {}
            s.privacy.store_sessions_locally = bool(priv.get("storeSessionsLocally", True))
            s.privacy.telemetry_enabled = bool(priv.get("telemetryEnabled", False))
            self.save(s)
            path.rename(path.with_suffix(".json.migrated"))
            log.info("imported legacy settings from %s", path)
            return True
        except Exception:
            log.exception("legacy settings import failed; leaving file in place")
            return False
