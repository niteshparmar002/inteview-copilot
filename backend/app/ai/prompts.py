"""Prompt construction and JSON schemas (strict-mode compatible).

Live answers follow these guidelines: conversational, clear, technically
accurate, concise by default, natural when spoken aloud, and grounded in the
resume and conversation, never generic. They never invent personal experience
the context doesn't support.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BeforeValidator

from ..contexts import Context
from ..resume.render import ResumeBlock
from .base import Message

JD_CHARS = 4_000
TRANSCRIPT_CHARS = 2_500


# ── Answer styles ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AnswerStyle:
    label: str
    max_tokens: int
    instruction: str


ANSWER_STYLES: dict[str, AnswerStyle] = {
    "normal": AnswerStyle(
        "Concise", 400,
        "Concise by default: 3–5 spoken sentences (about 60–110 words). Lead with the direct answer, then one "
        "supporting detail or example.",
    ),
    "short": AnswerStyle(
        "Short", 140,
        "Short: 1–2 sentences (under 40 words) with just the core point.",
    ),
    "detailed": AnswerStyle(
        "Detailed", 900,
        "Detailed: 150–250 words. Give the direct answer, how or why it works, a concrete example, and the key "
        "trade-off or caveat. Use short paragraphs.",
    ),
    "star": AnswerStyle(
        "STAR", 800,
        "STAR format, told as a story: Situation, Task, Action, Result in four short paragraphs (150–250 words). "
        "Open each with a natural spoken cue (\"At the time…\", \"I needed to…\", \"So I…\", \"In the end…\"), not "
        "a label. Spend most of it on Action (what *I* did, and why) and end with a concrete Result. Use a real "
        "situation from the resume or conversation; if none fits, keep the structure and put [placeholders] where "
        "the candidate's own specifics go.",
    ),
    "technical": AnswerStyle(
        "Technical", 900,
        "Technical explanation: 120–220 words. Define the concept precisely, explain how it works under the hood, "
        "then the trade-offs and when you'd choose it over the alternatives. Get the details right; if the answer "
        "depends on something, say what it depends on.",
    ),
    "example": AnswerStyle(
        "Example", 700,
        "Example-based: 100–180 words. State the point in one sentence, then walk through one concrete example. "
        "Use one from the candidate's resume when it fits; otherwise a clearly hypothetical one (\"Say you have…\"), "
        "never presented as their own experience. Close with what the example shows.",
    ),
}
_LEGACY_STYLES = {"shorter": "short"}


def _style(v: object) -> object:
    return _LEGACY_STYLES.get(v, v) if isinstance(v, str) else v


StyleName = Annotated[Literal["normal", "short", "detailed", "star", "technical", "example"], BeforeValidator(_style)]


def style_of(name: str) -> AnswerStyle:
    return ANSWER_STYLES.get(_LEGACY_STYLES.get(name, name), ANSWER_STYLES["normal"])


ANSWER_GUIDELINES = """You suggest what a job candidate could say out loud in a live interview.
- Write in the first person as the candidate, in the same language as the question.
- Make it conversational and easy to say aloud: plain words, short sentences, contractions are fine. No markdown \
headings, bold or tables, and no bullet lists unless the style calls for steps. Include code only if the question \
explicitly asks for code.
- Be technically accurate. Don't pad, hedge, or restate the question.
- Be specific, not generic. Answer this exact question and connect it to the target role, the job description and \
the candidate's background where they're relevant. Prefer concrete tools, numbers and trade-offs over platitudes.
- Personal experience: only mention employers, projects, technologies, numbers or results that appear in the resume \
or the conversation. If nothing there fits, don't invent any. Answer from solid general knowledge ("I'd approach it \
by…", "the usual approach is…"), or, when the question needs a personal story, leave a short [placeholder] for the \
candidate to fill in.
- If the question is ambiguous, answer the most likely interpretation.
- Start with the answer itself: no preamble ("Great question"), no closing summary."""


RESUME_WITHHELD = (
    "The candidate has a resume, but it was not shared with you. Don't guess at their employers, projects "
    "or numbers; where a personal example would help, write a short [placeholder] they can fill in."
)
NO_RESUME = "No resume was provided, so don't claim any specific personal work experience."


def context_block(ctx: Context | None, resume: ResumeBlock | None = None) -> str:
    """Role, job description, resume and notes. `resume` must come from
    `resume_for_prompt`, which has already applied the resume-sharing decision."""
    if ctx is None:
        return f"No job description was provided. {NO_RESUME}"
    parts = []
    if ctx.role or ctx.company:
        parts.append(f"Target role: {ctx.role or 'unspecified'} at {ctx.company or 'unspecified company'}.")
    if ctx.job_description:
        parts.append(f"Job description (excerpt):\n{ctx.job_description[:JD_CHARS]}")
    if resume and resume.text:
        parts.append(f"Candidate resume:\n{resume.text}")
    elif resume and resume.status == "withheld":
        parts.append(RESUME_WITHHELD)
    else:
        parts.append(NO_RESUME)
    if ctx.notes:
        parts.append(f"Candidate notes:\n{ctx.notes[:2000]}")
    return "\n\n".join(parts)


def live_answer_messages(question: str, recent_transcript: list[tuple[str, str]], ctx: Context | None, style: str,
                         resume: ResumeBlock | None = None) -> list[Message]:
    lines, total = [], 0
    for speaker, text in reversed(recent_transcript):
        line = f"{speaker}: {text}"
        if total + len(line) > TRANSCRIPT_CHARS:
            break
        lines.append(line)
        total += len(line)
    convo = "\n".join(reversed(lines)) or "(no earlier conversation)"
    system = f"{ANSWER_GUIDELINES}\n\nLength and format: {style_of(style).instruction}"
    user = f"{context_block(ctx, resume)}\n\nRecent conversation:\n{convo}\n\nInterviewer's question:\n{question}"
    return [Message("system", system), Message("user", user)]


# ── Mock interviews ─────────────────────────────────────────────────────────

CATEGORIES = [
    "Python", "Django", "Django REST Framework", "Angular", "React", "JavaScript", "TypeScript", "SQL",
    "PostgreSQL", "MySQL", "Redis", "WebSockets", "WebRTC", "System Design", "Microservices",
    "Cloud and DevOps", "Full Stack Development", "Behavioral Interview", "HR Interview", "Resume Deep Dive",
    "Custom Interview",
]
RESUME_CATEGORY = "Resume Deep Dive"
DIFFICULTIES = ["Beginner", "Intermediate", "Advanced", "Expert"]
EXPERIENCE = ["Student / Intern", "Junior (0–2 yrs)", "Mid-level (2–5 yrs)", "Senior (5–8 yrs)", "Staff / Lead (8+ yrs)"]

CRITERIA = [
    ("technicalCorrectness", "Technical correctness"),
    ("conceptUnderstanding", "Understanding of concepts"),
    ("explanationQuality", "Explanation quality"),
    ("practicalExperience", "Practical experience"),
    ("problemSolving", "Problem-solving approach"),
    ("communicationClarity", "Communication clarity"),
    ("completeness", "Completeness"),
]

PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["question", "topic", "expectedPoints"],
                "properties": {
                    "question": {"type": "string"},
                    "topic": {"type": "string"},
                    "expectedPoints": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}

_score = {"type": "number", "minimum": 0, "maximum": 10}
EVAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["criteria", "score", "strengths", "weaknesses", "missingPoints", "improvedAnswer", "followUpQuestion"],
    "properties": {
        "criteria": {
            "type": "object",
            "additionalProperties": False,
            "required": [k for k, _ in CRITERIA],
            "properties": {k: _score for k, _ in CRITERIA},
        },
        "score": _score,
        "strengths": {"type": "array", "items": {"type": "string"}},
        "weaknesses": {"type": "array", "items": {"type": "string"}},
        "missingPoints": {"type": "array", "items": {"type": "string"}},
        "improvedAnswer": {"type": "string"},
        "followUpQuestion": {"type": ["string", "null"]},
    },
}

REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["technicalPerformance", "communicationFeedback", "studyPlan"],
    "properties": {
        "technicalPerformance": {"type": "string"},
        "communicationFeedback": {"type": "string"},
        "studyPlan": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["topic", "why", "actions"],
                "properties": {
                    "topic": {"type": "string"},
                    "why": {"type": "string"},
                    "actions": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}

INTERVIEWER = (
    "You are an experienced, fair technical interviewer. Write questions the way a real interviewer "
    "would ask them aloud: one question at a time, no numbering, no answers."
)


def topic_label(category: str, custom: str | None) -> str:
    if category == "Custom Interview" or custom:
        return (custom or "general software engineering").strip()
    return category


def plan_messages(category: str, custom: str | None, experience: str, difficulty: str, n: int, ctx: Context | None,
                  resume: ResumeBlock | None = None) -> list[Message]:
    deep_dive = category == RESUME_CATEGORY
    how = (
        "Every question must be about something specific in the candidate's resume: a named project, role, "
        "technology choice, result or challenge. Probe how they built it, why they made their choices, what went "
        "wrong and what they'd change. Set the sub-topic to the resume item the question is about."
        if deep_dive else "Cover different sub-topics"
    )
    user = (
        f"Create {n} interview questions.\n"
        f"Interview type: {topic_label(category, custom)}\n"
        f"Candidate experience: {experience}\nDifficulty: {difficulty}\n"
        f"{how}, progressing from warm-up to harder questions. "
        "For each, give the sub-topic and 3–6 key points a strong answer should include.\n\n"
        f"{context_block(ctx, resume) if ctx else ''}"
    )
    return [Message("system", INTERVIEWER), Message("user", user.strip())]


def eval_messages(category: str, difficulty: str, experience: str, question: str, expected: list[str], answer: str, mode: str, allow_follow_up: bool) -> list[Message]:
    system = (
        "You evaluate interview answers fairly and specifically. Score each criterion 0–10 for the stated "
        "experience level and difficulty; `score` is your overall score out of 10. Judge only the text of the "
        "answer. The answer may be a speech transcript: ignore transcription errors and do NOT assess tone, pace, "
        "accent, filler words or confidence — they were not measured. `communicationClarity` means how clearly "
        "the ideas are structured and explained in the words given. An empty or off-topic answer scores 0–2. "
        "`improvedAnswer` is a concise model answer. "
        + ("Set `followUpQuestion` to one natural follow-up that probes a gap, or null if none is needed."
           if allow_follow_up else "Set `followUpQuestion` to null.")
    )
    user = (
        f"Interview: {category}, {difficulty}, candidate {experience}.\n"
        f"Question: {question}\n"
        f"Key points expected: {'; '.join(expected) or 'not specified'}\n"
        f"Answer ({'spoken, transcribed' if mode == 'voice' else 'typed'}):\n{answer.strip() or '(no answer)'}"
    )
    return [Message("system", system), Message("user", user)]


def report_messages(category: str, difficulty: str, experience: str, summary: str) -> list[Message]:
    system = (
        "You write the end-of-interview feedback report. Be specific, kind and actionable. Base everything on "
        "the per-question evaluations provided; do not invent results. Do not comment on voice, tone, pace or "
        "confidence — they were not measured. The study plan should have 3–6 items, weakest areas first."
    )
    user = f"Interview: {category}, {difficulty}, candidate {experience}.\n\nPer-question results:\n{summary}"
    return [Message("system", system), Message("user", user)]


# ── Resume coaching ─────────────────────────────────────────────────────────

PREPARE_KINDS = {
    "introduction": "Prepare a 60–90 second \"tell me about yourself\" answer that connects their background to the target role.",
    "project": "Prepare an answer explaining the project \"{target}\": the problem, their role, the architecture and key "
               "decisions, the result, and what they learned.",
    "challenge": "Prepare a STAR-format answer (situation, task, action, result) describing a hard technical challenge"
                 "{target_clause}, focusing on how they diagnosed and solved it.",
    "technology": "Prepare an answer explaining how they used {target}: what it is, why it was chosen over alternatives, "
                  "how they used it in their projects, trade-offs and pitfalls they hit.",
    "experience": "Prepare an answer walking through their experience{target_clause}: responsibilities, the most "
                  "impressive outcomes, and the skills it demonstrates for the target role.",
}

PREPARE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer", "talkingPoints", "followUps", "gaps"],
    "properties": {
        "answer": {"type": "string"},
        "talkingPoints": {"type": "array", "items": {"type": "string"}},
        "followUps": {"type": "array", "items": {"type": "string"}},
        "gaps": {"type": "array", "items": {"type": "string"}},
    },
}

RESUME_QUESTIONS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["question", "about", "kind"],
                "properties": {
                    "question": {"type": "string"},
                    "about": {"type": "string"},
                    "kind": {"type": "string", "enum": ["project", "experience", "technology", "behavioral", "challenge"]},
                },
            },
        }
    },
}

_GROUNDED = (
    "Use only facts from the resume. Never invent employers, projects, metrics or technologies. Where a strong "
    "answer needs a detail the resume doesn't give, write a short [placeholder] for the candidate to fill in and "
    "list it under `gaps`."
)


def prepare_messages(kind: str, target: str, ctx: Context, resume: ResumeBlock, style: str) -> list[Message]:
    target_clause = f" related to {target}" if target else ""
    task = PREPARE_KINDS[kind].format(target=target or "the main project", target_clause=target_clause)
    system = (
        "You are an interview coach helping a candidate prepare answers about their own background. Write the "
        f"`answer` in the first person, as the candidate would say it aloud. {_GROUNDED} "
        f"{style_of(style).instruction} `talkingPoints` are 3–6 short reminders; `followUps` are 3–5 questions an "
        "interviewer is likely to ask next."
    )
    return [Message("system", system), Message("user", f"{context_block(ctx, resume)}\n\nTask: {task}")]


def resume_questions_messages(n: int, focus: str, ctx: Context, resume: ResumeBlock) -> list[Message]:
    system = (
        INTERVIEWER + " You have read the candidate's resume and ask about their actual experience. "
        "Each question must reference a specific item from the resume; `about` names that item."
    )
    user = (
        f"Write {n} questions an interviewer would ask this candidate about their resume. Mix project deep-dives, "
        "technology choices, challenges, and experience questions"
        + (f", focusing on: {focus}" if focus else "")
        + f".\n\n{context_block(ctx, resume)}"
    )
    return [Message("system", system), Message("user", user)]
