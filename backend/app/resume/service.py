"""Resume-context service: import, review/edit, and use the candidate's resume.

* Import: extract text from PDF/DOCX/TXT and structure it, all locally.
* Edit: the user can correct the structured profile or the raw text.
* Use: render the relevant parts for prompts, prepare answers about the
  candidate's own projects and experience, and generate resume-based
  interview questions.

Resume content only reaches a provider through `ProviderManager` with
`resume=True`, which enforces the separate resume-sharing consent.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..contexts import Context, ContextRepo
from ..documents import extract_text
from ..ai import ProviderError, ProviderManager
from ..ai.prompts import (
    PREPARE_SCHEMA, StyleName, style_of, RESUME_QUESTIONS_SCHEMA, prepare_messages, resume_questions_messages,
)
from ..settings import Model
from .models import ResumeProfile
from .parser import parse_resume
from .render import ResumeBlock, resume_for_prompt

PrepareKind = Literal["introduction", "project", "challenge", "technology", "experience"]


class ResumeTextBody(Model):
    text: str = Field(max_length=60_000)
    reparse: bool = True


class PrepareBody(Model):
    kind: PrepareKind
    target: str = Field(default="", max_length=300)
    style: StyleName = "normal"


class QuestionsBody(Model):
    count: int = Field(default=8, ge=3, le=15)
    focus: str = Field(default="", max_length=300)


class NoResume(LookupError):
    pass


class ResumeContextService:
    def __init__(self, contexts: ContextRepo, hub: ProviderManager):
        self.contexts, self.hub = contexts, hub

    # ── import & edit ───────────────────────────────────────────────────────
    def import_file(self, cid: str, filename: str, data: bytes) -> Context | None:
        """Raises DocumentError for unreadable / unsupported files."""
        text = extract_text(filename, data)
        return self.contexts.set_resume(cid, filename, text, parse_resume(text), edited=False)

    def set_text(self, cid: str, body: ResumeTextBody) -> Context | None:
        ctx = self.contexts.get(cid)
        if ctx is None:
            return None
        text = body.text.strip()
        if not text:
            return self.clear(cid)
        filename = ctx.resume_filename or "Pasted text"
        if body.reparse or ctx.resume_profile is None:
            return self.contexts.set_resume(cid, filename, text, parse_resume(text), edited=False)
        return self.contexts.set_resume(cid, filename, text, ctx.resume_profile, edited=ctx.resume_profile_edited)

    def set_profile(self, cid: str, profile: ResumeProfile) -> Context | None:
        return self.contexts.set_profile(cid, _tidy(profile), edited=True)

    def reparse(self, cid: str) -> Context | None:
        """Discard edits and re-extract the profile from the stored text."""
        ctx = self.contexts.get(cid)
        if ctx is None:
            return None
        if not ctx.resume_text:
            raise NoResume("There's no resume text to extract from.")
        return self.contexts.set_profile(cid, parse_resume(ctx.resume_text), edited=False)

    def clear(self, cid: str) -> Context | None:
        return self.contexts.set_resume(cid, None, "", None)

    # ── use ─────────────────────────────────────────────────────────────────
    def block(self, ctx: Context | None, focus: str = "") -> ResumeBlock:
        """Resume context for the active provider, honouring resume consent."""
        return resume_for_prompt(ctx, self.hub.resume_allowed(), focus)

    def _require(self, cid: str, focus: str) -> tuple[Context, ResumeBlock]:
        ctx = self.contexts.get(cid)
        if ctx is None:
            raise KeyError(cid)
        block = self.block(ctx, focus)
        if block.status == "none":
            raise NoResume("Add a resume to this context first.")
        if block.status == "withheld":
            # Resume-only tools make no sense without the resume: raise the consent error
            # instead of sending a hollow prompt.
            self.hub.for_content(resume=True)
        return ctx, block

    async def prepare(self, cid: str, body: PrepareBody) -> dict:
        ctx, block = self._require(cid, f"{body.kind} {body.target}")
        max_tokens = max(600, style_of(body.style).max_tokens * 2)  # answer + talking points + follow-ups
        raw = await self.hub.json(prepare_messages(body.kind, body.target.strip(), ctx, block, body.style),
                                  schema=PREPARE_SCHEMA, name="resume_answer", max_tokens=max_tokens, resume=True)
        return {
            "kind": body.kind,
            "target": body.target,
            "answer": str(raw.get("answer", "")).strip(),
            "talkingPoints": _strs(raw.get("talkingPoints"), 8),
            "followUps": _strs(raw.get("followUps"), 6),
            "gaps": _strs(raw.get("gaps"), 8),
            "basedOn": block.focus,
        }

    async def questions(self, cid: str, body: QuestionsBody) -> dict:
        ctx, block = self._require(cid, body.focus)
        raw = await self.hub.json(resume_questions_messages(body.count, body.focus.strip(), ctx, block),
                                  schema=RESUME_QUESTIONS_SCHEMA, name="resume_questions", max_tokens=2000, resume=True)
        qs = [
            {"question": str(q.get("question", "")).strip(), "about": str(q.get("about", "")).strip(),
             "kind": str(q.get("kind", "project"))}
            for q in raw.get("questions", []) if isinstance(q, dict) and str(q.get("question", "")).strip()
        ][: body.count]
        if not qs:
            raise ProviderError("bad_response", "The model didn't produce any questions. Try again or pick another model.")
        return {"questions": qs}


def _strs(v, limit: int) -> list[str]:
    return [str(x).strip() for x in (v or []) if str(x).strip()][:limit] if isinstance(v, list) else []


def _clean_list(items: list[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        it = it.strip()
        if it and it.lower() not in seen:
            seen.add(it.lower())
            out.append(it)
    return out


def _tidy(p: ResumeProfile) -> ResumeProfile:
    """Normalise user edits: trim strings, drop blank entries and duplicate skills."""
    p = p.model_copy(deep=True)
    p.name, p.headline, p.summary, p.additional = p.name.strip(), p.headline.strip(), p.summary.strip(), p.additional.strip()
    p.skills = _clean_list(p.skills)
    p.certifications = _clean_list(p.certifications)
    for e in p.experience:
        e.title, e.company, e.start, e.end = e.title.strip(), e.company.strip(), e.start.strip(), e.end.strip()
        e.highlights = [h.strip() for h in e.highlights if h.strip()]
    p.experience = [e for e in p.experience if e.title or e.company or e.highlights]
    for pr in p.projects:
        pr.name, pr.description = pr.name.strip(), pr.description.strip()
        pr.technologies = _clean_list(pr.technologies)
        pr.highlights = [h.strip() for h in pr.highlights if h.strip()]
    p.projects = [pr for pr in p.projects if pr.name or pr.description or pr.highlights]
    for ed in p.education:
        ed.institution, ed.degree, ed.year = ed.institution.strip(), ed.degree.strip(), ed.year.strip()
    p.education = [ed for ed in p.education if ed.institution or ed.degree]
    return p
