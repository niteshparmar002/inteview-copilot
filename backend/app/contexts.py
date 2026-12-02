"""Interview contexts: the role, company, job description and resume the AI
uses to tailor answers and mock interviews. Stored locally only."""

from __future__ import annotations

import json
import logging
import uuid

from pydantic import Field

from .db import Database
from .resume.models import ResumeProfile
from .resume.parser import parse_resume
from .settings import Model

log = logging.getLogger(__name__)


class ContextIn(Model):
    name: str = Field(min_length=1, max_length=120)
    role: str = Field(default="", max_length=200)
    company: str = Field(default="", max_length=200)
    job_description: str = Field(default="", max_length=60_000)
    notes: str = Field(default="", max_length=20_000)


class Context(ContextIn):
    id: str
    resume_text: str = ""
    resume_filename: str | None = None
    # Structured, user-editable profile extracted locally from `resume_text`.
    resume_profile: ResumeProfile | None = None
    resume_profile_edited: bool = False
    created_at: str
    updated_at: str


class ContextRepo:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _row(row) -> Context:
        d = dict(row)
        raw = d.pop("resume_profile", None)
        profile = None
        if raw:
            try:
                profile = ResumeProfile.model_validate(json.loads(raw))
            except Exception:  # corrupt JSON: re-extract rather than fail
                log.warning("stored resume profile invalid; re-extracting")
        if profile is None and d.get("resume_text"):
            profile = parse_resume(d["resume_text"])  # contexts saved before v3
        d["resume_profile"] = profile
        d["resume_profile_edited"] = bool(d.get("resume_profile_edited"))
        return Context.model_validate(d)

    def list(self) -> list[Context]:
        return [self._row(r) for r in self.db.query("SELECT * FROM contexts ORDER BY updated_at DESC")]

    def get(self, cid: str | None) -> Context | None:
        if not cid:
            return None
        rows = self.db.query("SELECT * FROM contexts WHERE id = ?", (cid,))
        return self._row(rows[0]) if rows else None

    def create(self, body: ContextIn) -> Context:
        cid = str(uuid.uuid4())
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO contexts(id, name, role, company, job_description, notes) VALUES (?,?,?,?,?,?)",
                (cid, body.name, body.role, body.company, body.job_description, body.notes),
            )
        return self.get(cid)  # type: ignore[return-value]

    def update(self, cid: str, body: ContextIn) -> Context | None:
        with self.db.tx() as c:
            n = c.execute(
                "UPDATE contexts SET name=?, role=?, company=?, job_description=?, notes=?, "
                "updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?",
                (body.name, body.role, body.company, body.job_description, body.notes, cid),
            ).rowcount
        return self.get(cid) if n else None

    def set_resume(self, cid: str, filename: str | None, text: str, profile: ResumeProfile | None = None,
                   edited: bool = False) -> Context | None:
        """Replace the resume text and its profile (None profile = clear it)."""
        blob = json.dumps(profile.model_dump(mode="json", by_alias=True)) if profile else None
        with self.db.tx() as c:
            n = c.execute(
                "UPDATE contexts SET resume_text=?, resume_filename=?, resume_profile=?, resume_profile_edited=?, "
                "updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?",
                (text, filename, blob, int(edited), cid),
            ).rowcount
        return self.get(cid) if n else None

    def set_profile(self, cid: str, profile: ResumeProfile, edited: bool = True) -> Context | None:
        blob = json.dumps(profile.model_dump(mode="json", by_alias=True))
        with self.db.tx() as c:
            n = c.execute(
                "UPDATE contexts SET resume_profile=?, resume_profile_edited=?, "
                "updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?",
                (blob, int(edited), cid),
            ).rowcount
        return self.get(cid) if n else None

    def delete(self, cid: str) -> bool:
        with self.db.tx() as c:
            return c.execute("DELETE FROM contexts WHERE id = ?", (cid,)).rowcount > 0
