"""Mode B — mock interview engine.

The AI plans questions up front (with the key points a strong answer should
cover), evaluates each answer against a fixed rubric, may ask one follow-up
per question, and writes a final report. All numeric aggregates in the
report are computed here from the per-question scores — the model only
writes the narrative.
"""

from __future__ import annotations

import json
import time
import uuid
from statistics import mean
from typing import Literal

from pydantic import Field, field_validator

from .contexts import ContextRepo
from .db import Database
from .ai import ProviderError, ProviderManager
from .ai.prompts import (
    CATEGORIES, CRITERIA, DIFFICULTIES, EVAL_SCHEMA, EXPERIENCE, PLAN_SCHEMA, REPORT_SCHEMA, RESUME_CATEGORY,
    eval_messages, plan_messages, report_messages, topic_label,
)
from .resume.render import resume_for_prompt
from .settings import Model, SettingsRepo

MIN_Q, MAX_Q = 3, 15
MINUTES_PER_QUESTION = 4


class MockStart(Model):
    category: str
    custom_topic: str | None = Field(default=None, max_length=200)
    experience: str = EXPERIENCE[2]
    difficulty: str = "Intermediate"
    duration_min: int = Field(default=20, ge=5, le=90)
    context_id: str | None = None
    follow_ups: bool = True

    @field_validator("category")
    @classmethod
    def _cat(cls, v: str) -> str:
        if v not in CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(CATEGORIES)}")
        return v

    @field_validator("difficulty")
    @classmethod
    def _diff(cls, v: str) -> str:
        if v not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of: {', '.join(DIFFICULTIES)}")
        return v


class AnswerBody(Model):
    question_id: int
    answer: str = Field(default="", max_length=20_000)
    mode: Literal["text", "voice"] = "text"
    skip: bool = False


def _clamp(x, lo=0.0, hi=10.0) -> float:
    try:
        return round(max(lo, min(hi, float(x))), 1)
    except (TypeError, ValueError):
        return 0.0


def normalize_evaluation(raw: dict) -> dict:
    criteria = {k: _clamp((raw.get("criteria") or {}).get(k, 0)) for k, _ in CRITERIA}
    score = raw.get("score")
    score = _clamp(score) if score is not None else round(mean(criteria.values()), 1)
    lst = lambda k: [str(x).strip() for x in (raw.get(k) or []) if str(x).strip()][:8]  # noqa: E731
    fu = raw.get("followUpQuestion")
    return {
        "criteria": criteria,
        "score": score,
        "strengths": lst("strengths"),
        "weaknesses": lst("weaknesses"),
        "missingPoints": lst("missingPoints"),
        "improvedAnswer": str(raw.get("improvedAnswer") or "").strip(),
        "followUpQuestion": fu.strip() if isinstance(fu, str) and fu.strip() else None,
    }


def aggregate(questions: list[dict]) -> dict:
    """Deterministic report numbers from per-question evaluations."""
    evaluated = [q for q in questions if q.get("evaluation")]
    scores = [q["evaluation"]["score"] for q in evaluated]
    by_criterion = {
        k: round(mean(q["evaluation"]["criteria"][k] for q in evaluated), 1) if evaluated else None for k, _ in CRITERIA
    }
    topics: dict[str, list[float]] = {}
    for q in evaluated:
        topics.setdefault(q.get("topic") or "General", []).append(q["evaluation"]["score"])
    topic_avg = sorted(((t, round(mean(v), 1)) for t, v in topics.items()), key=lambda x: -x[1])
    technical = [by_criterion[k] for k in ("technicalCorrectness", "conceptUnderstanding", "practicalExperience", "problemSolving", "completeness") if by_criterion[k] is not None]
    return {
        "overallScore": round(mean(scores), 1) if scores else None,
        "technicalScore": round(mean(technical), 1) if technical else None,
        "communicationScore": by_criterion["communicationClarity"],
        "criteria": by_criterion,
        "topics": [{"topic": t, "score": s} for t, s in topic_avg],
        "strongestTopics": [t for t, s in topic_avg[:2] if s >= 6] if len(topic_avg) > 1 else [t for t, s in topic_avg if s >= 6],
        "weakestTopics": [t for t, s in reversed(topic_avg[-2:]) if s < 7] if len(topic_avg) > 1 else [t for t, s in topic_avg if s < 7],
        "answered": len(evaluated),
        "skipped": sum(1 for q in questions if q.get("skipped")),
        "asked": len(questions),
    }


class MockEngine:
    def __init__(self, db: Database, settings: SettingsRepo, contexts: ContextRepo, hub: ProviderManager):
        self.db, self.settings, self.contexts, self.hub = db, settings, contexts, hub

    # ── persistence helpers ─────────────────────────────────────────────────
    def _meta(self, sid: str) -> dict:
        rows = self.db.query("SELECT metadata, kind, ended_at, summary, started_at, title FROM sessions WHERE id = ?", (sid,))
        if not rows or rows[0]["kind"] != "mock":
            raise KeyError("mock interview not found")
        try:
            meta = json.loads(rows[0]["metadata"] or "{}")
        except json.JSONDecodeError:
            meta = {}
        return dict(rows[0]) | {"metadata": meta if isinstance(meta, dict) else {}}

    @staticmethod
    def _resumable(meta: dict) -> bool:
        """Sessions written before the mock engine (or with damaged metadata) can be viewed, not continued."""
        return isinstance(meta.get("config"), dict) and isinstance(meta.get("plan"), list) and "startedAtEpoch" in meta

    def _config(self, m: dict) -> dict:
        cfg = m["metadata"].get("config")
        if isinstance(cfg, dict) and "durationMin" in cfg:
            return cfg
        return {"category": m["title"] or "Custom Interview", "customTopic": None, "experience": EXPERIENCE[2],
                "difficulty": "Intermediate", "durationMin": 0, "contextId": None, "followUps": False}

    def _save_meta(self, sid: str, meta: dict) -> None:
        with self.db.tx() as c:
            c.execute("UPDATE sessions SET metadata = ? WHERE id = ?", (json.dumps(meta), sid))

    def _add_question(self, sid: str, text: str, topic: str | None, expected: list[str], parent: int | None = None) -> dict:
        with self.db.tx() as c:
            ordinal = c.execute("SELECT COALESCE(MAX(ordinal), 0) + 1 FROM mock_questions WHERE session_id = ?", (sid,)).fetchone()[0]
            qid = c.execute(
                "INSERT INTO mock_questions(session_id, ordinal, question, category, topic, expected_points, parent_id) VALUES (?,?,?,?,?,?,?)",
                (sid, ordinal, text, "follow-up" if parent else "planned", topic, json.dumps(expected), parent),
            ).lastrowid
        return self._question(qid)

    def _question(self, qid: int) -> dict:
        r = self.db.query("SELECT * FROM mock_questions WHERE id = ?", (qid,))[0]
        ev = self.db.query("SELECT score, rubric FROM evaluations WHERE question_id = ? ORDER BY id DESC LIMIT 1", (qid,))
        evaluation = None
        if ev:
            evaluation = json.loads(ev[0]["rubric"]) | {"score": ev[0]["score"]}
        return {
            "id": r["id"], "ordinal": r["ordinal"], "question": r["question"], "topic": r["topic"],
            "isFollowUp": r["parent_id"] is not None, "parentId": r["parent_id"],
            "expectedPoints": json.loads(r["expected_points"] or "[]"), "answer": r["user_answer"],
            "answerMode": r["answer_mode"], "answeredAt": r["answered_at"],
            "skipped": r["user_answer"] == "" and r["answered_at"] is not None,
            "evaluation": evaluation,
        }

    def _questions(self, sid: str) -> list[dict]:
        return [self._question(r["id"]) for r in self.db.query("SELECT id FROM mock_questions WHERE session_id = ? ORDER BY ordinal", (sid,))]

    def get(self, sid: str) -> dict:
        m = self._meta(sid)
        meta = m["metadata"]
        qs = self._questions(sid)
        resumable = self._resumable(meta)
        config = self._config(m)
        current = next((q for q in qs if q["answeredAt"] is None), None) if resumable else None
        elapsed = time.time() - meta["startedAtEpoch"] if resumable else 0
        try:
            report = json.loads(m["summary"]) if m["summary"] else None
        except json.JSONDecodeError:
            report = None
        return {
            "id": sid, "title": m["title"], "config": config, "startedAt": m["started_at"], "endedAt": m["ended_at"],
            "elapsedS": int(elapsed), "durationS": config["durationMin"] * 60,
            "plannedCount": len(meta["plan"]) if resumable else len(qs),
            "questions": qs, "current": current, "finished": m["ended_at"] is not None or not resumable,
            "report": report if isinstance(report, dict) else None,
        }

    # ── flow ────────────────────────────────────────────────────────────────
    async def start(self, body: MockStart) -> dict:
        ctx = self.contexts.get(body.context_id)
        resume = resume_for_prompt(ctx, self.hub.resume_allowed(), focus=topic_label(body.category, body.custom_topic))
        if body.category == RESUME_CATEGORY:
            if resume.status == "none":
                raise ValueError("A resume deep dive needs an interview context with a resume.")
            if resume.status == "withheld":
                self.hub.for_content(resume=True)  # raises the resume-consent error
        n = max(MIN_Q, min(MAX_Q, round(body.duration_min / MINUTES_PER_QUESTION)))
        raw = await self.hub.json(
            plan_messages(body.category, body.custom_topic, body.experience, body.difficulty, n, ctx, resume),
            schema=PLAN_SCHEMA, name="interview_plan", max_tokens=2500, resume=resume.status == "used",
        )
        plan = [
            {"question": str(q.get("question", "")).strip(), "topic": str(q.get("topic", "")).strip() or None,
             "expectedPoints": [str(p) for p in (q.get("expectedPoints") or [])][:8]}
            for q in raw.get("questions", []) if str(q.get("question", "")).strip()
        ][:n]
        if not plan:
            raise ProviderError("bad_response", "The model didn't produce any interview questions. Try again or pick another model.")
        sid = str(uuid.uuid4())
        config = body.model_dump(by_alias=True)
        meta = {"config": config, "plan": plan, "planIndex": 1, "startedAtEpoch": time.time(),
                "provider": self.settings.get().ai.provider}
        title = f"{topic_label(body.category, body.custom_topic)} · {body.difficulty}"
        with self.db.tx() as c:
            c.execute("INSERT INTO sessions(id, kind, title, metadata) VALUES (?, 'mock', ?, ?)", (sid, title, json.dumps(meta)))
        first = plan[0]
        self._add_question(sid, first["question"], first["topic"], first["expectedPoints"])
        return self.get(sid)

    def _time_up(self, meta: dict) -> bool:
        return time.time() - meta["startedAtEpoch"] >= meta["config"]["durationMin"] * 60

    async def answer(self, sid: str, body: AnswerBody) -> dict:
        m = self._meta(sid)
        if not self._resumable(m["metadata"]):
            raise ValueError("This interview was saved by an older version and can't be continued. Start a new one.")
        if m["ended_at"]:
            raise ValueError("this interview has finished")
        meta = m["metadata"]
        q = self._question(body.question_id)
        if q["answeredAt"] is not None:
            raise ValueError("question already answered")
        cfg = meta["config"]
        evaluation = None
        if not body.skip:
            allow_fu = cfg["followUps"] and not q["isFollowUp"] and not self._time_up(meta)
            raw = await self.hub.json(
                eval_messages(topic_label(cfg["category"], cfg.get("customTopic")), cfg["difficulty"], cfg["experience"],
                              q["question"], q["expectedPoints"], body.answer, body.mode, allow_fu),
                schema=EVAL_SCHEMA, name="answer_evaluation", max_tokens=1800,
            )
            evaluation = normalize_evaluation(raw)
            if not allow_fu:
                evaluation["followUpQuestion"] = None
        with self.db.tx() as c:
            c.execute(
                "UPDATE mock_questions SET user_answer = ?, answer_mode = ?, answered_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id = ?",
                ("" if body.skip else body.answer, body.mode, q["id"]),
            )
            if evaluation:
                rubric = {k: v for k, v in evaluation.items() if k != "score"}
                c.execute("INSERT INTO evaluations(session_id, question_id, score, rubric, feedback) VALUES (?,?,?,?,?)",
                          (sid, q["id"], evaluation["score"], json.dumps(rubric), "\n".join(evaluation["weaknesses"])))
        # Next: a follow-up on this question, else the next planned question.
        nxt = None
        if evaluation and evaluation["followUpQuestion"]:
            nxt = self._add_question(sid, evaluation["followUpQuestion"], q["topic"], [], parent=q["id"])
        elif meta["planIndex"] < len(meta["plan"]) and not self._time_up(meta):
            item = meta["plan"][meta["planIndex"]]
            meta["planIndex"] += 1
            self._save_meta(sid, meta)
            nxt = self._add_question(sid, item["question"], item["topic"], item["expectedPoints"])
        return {"evaluation": evaluation, "next": nxt, "done": nxt is None, "interview": self.get(sid)}

    async def finish(self, sid: str) -> dict:
        m = self._meta(sid)
        if m["summary"] or not self._resumable(m["metadata"]):
            return self.get(sid)
        cfg = m["metadata"]["config"]
        qs = self._questions(sid)
        agg = aggregate(qs)
        narrative, error = None, None
        if agg["answered"]:
            lines = []
            for q in qs:
                if q["evaluation"]:
                    e = q["evaluation"]
                    lines.append(f"- [{q['topic'] or 'General'}] {q['question']}\n  score {e['score']}/10; strengths: {'; '.join(e['strengths'][:3])}; "
                                 f"weaknesses: {'; '.join(e['weaknesses'][:3])}; missing: {'; '.join(e['missingPoints'][:3])}")
                elif q["skipped"]:
                    lines.append(f"- [{q['topic'] or 'General'}] {q['question']}\n  skipped")
            try:
                narrative = await self.hub.json(report_messages(topic_label(cfg["category"], cfg.get("customTopic")), cfg["difficulty"],
                                                                cfg["experience"], "\n".join(lines)),
                                                schema=REPORT_SCHEMA, name="interview_report", max_tokens=2000)
            except ProviderError as e:
                error = e.message
        report = agg | {
            "technicalPerformance": (narrative or {}).get("technicalPerformance"),
            "communicationFeedback": (narrative or {}).get("communicationFeedback"),
            "studyPlan": (narrative or {}).get("studyPlan", []),
            "narrativeError": error,
            "measurementNote": "Scores are based on the content of your answers only. Voice, tone, pace and filler words were not measured.",
        }
        with self.db.tx() as c:
            c.execute("UPDATE sessions SET summary = ?, ended_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id = ?",
                      (json.dumps(report), sid))
        result = self.get(sid)
        if not self.settings.get().privacy.store_sessions_locally:
            with self.db.tx() as c:  # user opted out of history: keep nothing
                c.execute("DELETE FROM sessions WHERE id = ?", (sid,))
            result["notSaved"] = True
        return result
