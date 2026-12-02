"""Render resume context for a prompt, most relevant parts first.

The candidate's name and contact details are never rendered: answers are
written in the first person, so the model doesn't need them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import Experience, Project, ResumeProfile
from .parser import find_technologies, redact_contact

RESUME_CHARS = 6_000

_STOP = set(
    "a an and are as at be by can could did do does for from had has have how i in is it its me my of on or our "
    "she so tell that the their them then there these they this to tools us used using was we were what when "
    "where which who why will with would you your about walk through describe explain give example time project "
    "projects worked work role experience team".split()
)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#.]{2,}", text.lower()) if t not in _STOP}


@dataclass
class ResumeBlock:
    text: str | None
    status: str  # "used" | "withheld" | "none"
    focus: list[str] = field(default_factory=list)  # entries judged relevant to the question


def _exp_label(e: Experience) -> str:
    label = " at ".join(x for x in (e.title, e.company) if x) or "Role"
    dates = " – ".join(x for x in (e.start, e.end) if x)
    return f"{label} ({dates})" if dates else label


def _score(entry_text: str, names: list[str], focus_text: str, focus_tokens: set[str], focus_tech: set[str]) -> float:
    s = 0.0
    low = focus_text.lower()
    for n in names:
        if n and len(n) >= 3 and n.lower() in low:
            s += 5  # the question names this project / company / role
    s += 2 * len(focus_tech & {t.lower() for t in find_technologies(entry_text)})
    s += len(focus_tokens & _tokens(entry_text)) * 0.5
    return s


def relevant_entries(profile: ResumeProfile, focus: str, limit: int = 3) -> list[tuple[str, Experience | Project]]:
    """Projects / roles most related to `focus` (e.g. an interview question)."""
    if not focus.strip():
        return []
    ft = _tokens(focus)
    ftech = {t.lower() for t in find_technologies(focus)}
    scored: list[tuple[float, int, str, Experience | Project]] = []
    for i, p in enumerate(profile.projects):
        text = " ".join([p.name, p.description, *p.technologies, *p.highlights])
        scored.append((_score(text, [p.name], focus, ft, ftech), i, "project", p))
    for i, e in enumerate(profile.experience):
        text = " ".join([e.title, e.company, *e.highlights])
        scored.append((_score(text, [e.company, e.title], focus, ft, ftech), i, "experience", e))
    scored = [x for x in scored if x[0] >= 1.5]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [(kind, entry) for _, _, kind, entry in scored[:limit]]


def entry_label(kind: str, entry: Experience | Project) -> str:
    return entry.name if isinstance(entry, Project) else _exp_label(entry)  # type: ignore[union-attr]


def _render_project(p: Project, full: bool) -> list[str]:
    head = f"- Project: {p.name or 'Untitled'}"
    if p.technologies:
        head += f" [{', '.join(p.technologies[:12])}]"
    lines = [head]
    if p.description:
        lines.append(f"  {p.description}")
    lines += [f"  • {h}" for h in (p.highlights if full else p.highlights[:2])]
    return lines


def _render_exp(e: Experience, full: bool) -> list[str]:
    return [f"- {_exp_label(e)}"] + [f"  • {h}" for h in (e.highlights if full else e.highlights[:2])]


def render_profile(profile: ResumeProfile, focus: str = "", budget: int = RESUME_CHARS) -> tuple[str, list[str]]:
    rel = relevant_entries(profile, focus)
    rel_ids = {id(e) for _, e in rel}
    out: list[str] = []
    if profile.headline:
        out.append(f"Headline: {profile.headline}")
    if profile.summary:
        out.append(f"Summary: {profile.summary}")
    if rel:
        out.append("Most relevant to this question:")
        for kind, e in rel:
            out += _render_project(e, True) if kind == "project" else _render_exp(e, True)  # type: ignore[arg-type]
    if profile.skills:
        out.append(f"Skills: {', '.join(profile.skills[:60])}")
    others_e = [e for e in profile.experience if id(e) not in rel_ids]
    if others_e:
        out.append("Experience:" if not rel else "Other experience:")
        for e in others_e:
            out += _render_exp(e, not rel)
    others_p = [p for p in profile.projects if id(p) not in rel_ids]
    if others_p:
        out.append("Projects:" if not rel else "Other projects:")
        for p in others_p:
            out += _render_project(p, not rel)
    if profile.education:
        out.append("Education: " + "; ".join(
            ", ".join(x for x in (ed.degree, ed.institution, ed.year) if x) for ed in profile.education))
    if profile.certifications:
        out.append(f"Certifications: {'; '.join(profile.certifications)}")
    if profile.additional:
        out.append(f"Additional: {redact_contact(profile.additional)[:1200]}")
    text = "\n".join(out)
    if len(text) > budget:
        text = text[:budget].rsplit("\n", 1)[0] + "\n…"
    return text, [entry_label(k, e) for k, e in rel]


def resume_for_prompt(ctx, allowed: bool, focus: str = "", budget: int = RESUME_CHARS) -> ResumeBlock:
    """Resume context for a prompt, honouring the resume-sharing decision.

    `ctx` is a `contexts.Context` (or None). When `allowed` is False the resume
    is not included at all — only a note that it was withheld.
    """
    if ctx is None or not (ctx.resume_text or (ctx.resume_profile and not ctx.resume_profile.is_empty())):
        return ResumeBlock(None, "none")
    if not allowed:
        return ResumeBlock(None, "withheld")
    profile: ResumeProfile | None = ctx.resume_profile
    if profile and (ctx.resume_profile_edited or profile.is_substantial()):
        text, focus_labels = render_profile(profile, focus, budget)
        return ResumeBlock(text, "used", focus_labels)
    # Extraction found little structure: fall back to the raw text, minus contact details and name.
    raw = ctx.resume_text
    if profile and profile.name:
        raw = raw.replace(profile.name, "[name]")
    return ResumeBlock(redact_contact(raw)[:budget], "used")
