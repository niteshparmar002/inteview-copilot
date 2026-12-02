"""SQLite storage: one file in the OS app-data dir, forward-only migrations.

Uses the stdlib `sqlite3` module (no ORM) — the schema is small, and this
keeps the frozen sidecar lean. WAL mode lets the WebSocket/event writers and
REST readers proceed concurrently.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DB_FILE = "interview-copilot.db"

# Append-only. Never edit a migration that has shipped; add a new one.
MIGRATIONS: list[str] = [
    # v1 — initial schema
    """
    CREATE TABLE settings (
        key        TEXT PRIMARY KEY,
        value      TEXT NOT NULL,              -- JSON
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
    );

    CREATE TABLE sessions (
        id          TEXT PRIMARY KEY,          -- uuid4
        kind        TEXT NOT NULL CHECK (kind IN ('live','mock')),
        title       TEXT NOT NULL DEFAULT '',
        language    TEXT,                      -- detected / chosen BCP-47 code
        started_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
        ended_at    TEXT,
        summary     TEXT,
        metadata    TEXT NOT NULL DEFAULT '{}' -- JSON: role, company, JD hash, ...
    );
    CREATE INDEX idx_sessions_started ON sessions(started_at DESC);

    CREATE TABLE transcript_segments (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        source      TEXT NOT NULL CHECK (source IN ('mic','system')),
        speaker     TEXT,                      -- 'you' | 'interviewer' | diarized label
        text        TEXT NOT NULL,
        language    TEXT,
        start_ms    INTEGER NOT NULL,
        end_ms      INTEGER NOT NULL,
        is_final    INTEGER NOT NULL DEFAULT 1,
        created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
    );
    CREATE INDEX idx_segments_session ON transcript_segments(session_id, start_ms);

    CREATE TABLE answers (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        segment_id  INTEGER REFERENCES transcript_segments(id) ON DELETE SET NULL,
        question    TEXT NOT NULL,
        answer      TEXT NOT NULL,
        provider    TEXT NOT NULL,
        model       TEXT NOT NULL,
        latency_ms  INTEGER,
        created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
    );
    CREATE INDEX idx_answers_session ON answers(session_id);

    CREATE TABLE mock_questions (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        ordinal     INTEGER NOT NULL,
        question    TEXT NOT NULL,
        category    TEXT,
        difficulty  TEXT,
        user_answer TEXT,
        created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
        UNIQUE (session_id, ordinal)
    );

    CREATE TABLE evaluations (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        question_id INTEGER REFERENCES mock_questions(id) ON DELETE CASCADE,
        score       REAL,
        rubric      TEXT NOT NULL DEFAULT '{}', -- JSON
        feedback    TEXT,
        created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
    );
    CREATE INDEX idx_evaluations_session ON evaluations(session_id);
    """,
    # v2 — interview contexts (resume / job description), answer styles, mock follow-ups
    """
    CREATE TABLE contexts (
        id              TEXT PRIMARY KEY,
        name            TEXT NOT NULL,
        role            TEXT NOT NULL DEFAULT '',
        company         TEXT NOT NULL DEFAULT '',
        job_description TEXT NOT NULL DEFAULT '',
        resume_text     TEXT NOT NULL DEFAULT '',
        resume_filename TEXT,
        notes           TEXT NOT NULL DEFAULT '',
        created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
        updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
    );
    ALTER TABLE answers ADD COLUMN style TEXT NOT NULL DEFAULT 'normal';
    ALTER TABLE answers ADD COLUMN first_token_ms INTEGER;
    ALTER TABLE mock_questions ADD COLUMN parent_id INTEGER REFERENCES mock_questions(id) ON DELETE CASCADE;
    ALTER TABLE mock_questions ADD COLUMN topic TEXT;
    ALTER TABLE mock_questions ADD COLUMN expected_points TEXT NOT NULL DEFAULT '[]';
    ALTER TABLE mock_questions ADD COLUMN answer_mode TEXT;
    ALTER TABLE mock_questions ADD COLUMN answered_at TEXT;
    """,
    # v3 — structured, user-editable resume profile extracted locally from resume_text
    """
    ALTER TABLE contexts ADD COLUMN resume_profile TEXT;                 -- JSON ResumeProfile, NULL = not extracted yet
    ALTER TABLE contexts ADD COLUMN resume_profile_edited INTEGER NOT NULL DEFAULT 0;
    """,
]


class MigrationError(RuntimeError):
    pass


class NewerSchemaError(RuntimeError):
    pass


class Database:
    """Thread-safe wrapper. One connection, serialized by a lock — SQLite is
    fast enough for this workload and it avoids cross-thread surprises."""

    def __init__(self, data_dir: Path):
        data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / DB_FILE
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._refuse_newer()  # before anything writes to the file (even switching to WAL)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self.migrate()

    @property
    def schema_version(self) -> int:
        return self._conn.execute("PRAGMA user_version").fetchone()[0]

    def _refuse_newer(self) -> None:
        current = self.schema_version
        if current > len(MIGRATIONS):
            self._conn.close()
            raise NewerSchemaError(
                f"This data was created by a newer version of Interview Copilot (database schema v{current}; "
                f"this version understands up to v{len(MIGRATIONS)}). Install the latest version to open it. "
                "Your data has not been changed."
            )

    def migrate(self) -> None:
        with self._lock:
            self._refuse_newer()
            current = self.schema_version
            for version, sql in enumerate(MIGRATIONS[current:], start=current + 1):
                # executescript commits implicitly; wrap so a failed migration rolls back.
                try:
                    self._conn.executescript(f"BEGIN;\n{sql}\nPRAGMA user_version={version};\nCOMMIT;")
                except sqlite3.Error as e:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")  # release the write lock now, not at GC
                    self._conn.close()
                    raise MigrationError(
                        f"Upgrading the local database to schema v{version} failed ({e}). "
                        f"It was left unchanged at v{version - 1}."
                    ) from e

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
