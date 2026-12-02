"""Interview session repository (history, deletion)."""

from __future__ import annotations

import json
import uuid
from typing import Literal

from pydantic import Field

from .db import Database
from .settings import Model


class SessionCreate(Model):
    kind: Literal["live", "mock"]
    title: str = Field(default="", max_length=200)
    metadata: dict = Field(default_factory=dict)


class SessionSummary(Model):
    id: str
    kind: str
    title: str
    language: str | None
    started_at: str
    ended_at: str | None
    summary: str | None
    segment_count: int
    answer_count: int


class SessionRepo:
    def __init__(self, db: Database):
        self.db = db

    def create(self, body: SessionCreate) -> SessionSummary:
        sid = str(uuid.uuid4())
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO sessions(id, kind, title, metadata) VALUES(?,?,?,?)",
                (sid, body.kind, body.title, json.dumps(body.metadata)),
            )
        got = self.get(sid)
        assert got is not None
        return got

    _SELECT = """
        SELECT s.id, s.kind, s.title, s.language, s.started_at, s.ended_at, s.summary,
               (SELECT COUNT(*) FROM transcript_segments t WHERE t.session_id = s.id) AS segment_count,
               (SELECT COUNT(*) FROM answers a WHERE a.session_id = s.id) AS answer_count
        FROM sessions s
    """

    def list(self, limit: int = 50, offset: int = 0) -> list[SessionSummary]:
        rows = self.db.query(self._SELECT + " ORDER BY s.started_at DESC LIMIT ? OFFSET ?", (limit, offset))
        return [SessionSummary.model_validate(dict(r)) for r in rows]

    def get(self, sid: str) -> SessionSummary | None:
        rows = self.db.query(self._SELECT + " WHERE s.id = ?", (sid,))
        return SessionSummary.model_validate(dict(rows[0])) if rows else None

    def delete(self, sid: str) -> bool:
        with self.db.tx() as c:
            return c.execute("DELETE FROM sessions WHERE id = ?", (sid,)).rowcount > 0

    def delete_all(self) -> int:
        """Delete every session and (via ON DELETE CASCADE) all transcripts,
        answers, mock questions and evaluations. Settings are kept."""
        with self.db.tx() as c:
            n = c.execute("DELETE FROM sessions").rowcount
        # Reclaim space so deleted content isn't left in free pages.
        with self.db._lock:
            self.db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.db._conn.execute("VACUUM")
        return n
