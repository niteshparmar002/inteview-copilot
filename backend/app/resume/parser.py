"""Turn extracted resume text into a `ResumeProfile` — locally, with no model.

Heuristic by design: resumes have no standard layout, so this aims for a good
first draft that the user then reviews and edits in the app. It never makes a
network call and never sees the original file, only the extracted text.

Contact details are recognised so they can be *excluded*; they are never
copied into the profile.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import Education, Experience, Project, ResumeProfile

# ── vocabulary ──────────────────────────────────────────────────────────────

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "profile", "professional summary", "career summary", "about", "about me", "objective",
                "career objective", "professional profile", "overview"),
    "experience": ("experience", "work experience", "professional experience", "employment", "employment history",
                   "work history", "career history", "relevant experience", "internships", "internship"),
    "projects": ("projects", "personal projects", "key projects", "selected projects", "academic projects",
                 "side projects", "notable projects", "project experience", "open source"),
    "skills": ("skills", "technical skills", "core skills", "key skills", "technologies", "tech stack",
               "core competencies", "skills and tools", "tools", "technical proficiencies", "competencies",
               "skills summary", "technical expertise"),
    "education": ("education", "academic background", "qualifications", "education and training", "academics"),
    "certifications": ("certifications", "certificates", "licenses and certifications", "certifications and licenses",
                       "courses", "certifications and courses"),
    "additional": ("awards", "achievements", "honors", "honours", "awards and achievements", "publications",
                   "languages", "interests", "hobbies", "volunteering", "volunteer experience", "leadership",
                   "activities", "extracurricular activities", "patents", "talks", "additional information"),
    "ignore": ("contact", "contact information", "personal details", "personal information", "references"),
}
_HEADINGS = {alias: key for key, aliases in SECTION_ALIASES.items() for alias in aliases}

# Recognised technologies (skills found anywhere in the resume are merged in).
TECH_TERMS = (
    "Python", "Java", "JavaScript", "TypeScript", "Kotlin", "Swift", "Rust", "Golang", "Go", "C++", "C#", "Ruby",
    "PHP", "Scala", "Elixir", "Dart", "Bash", "SQL", "HTML", "CSS", "Sass",
    "React", "React Native", "Next.js", "Vue", "Nuxt", "Angular", "Svelte", "Redux", "Tailwind", "jQuery",
    "Node.js", "Express", "NestJS", "Django", "Django REST Framework", "Flask", "FastAPI", "Spring", "Spring Boot",
    "Rails", "Laravel", ".NET", "ASP.NET", "GraphQL", "REST", "gRPC", "WebSockets", "WebRTC", "Celery",
    "PostgreSQL", "MySQL", "SQLite", "MongoDB", "Redis", "Elasticsearch", "Cassandra", "DynamoDB", "Kafka",
    "RabbitMQ", "Snowflake", "BigQuery", "Spark", "Airflow", "dbt",
    "AWS", "GCP", "Azure", "Docker", "Kubernetes", "Terraform", "Ansible", "Jenkins", "GitHub Actions",
    "GitLab CI", "CI/CD", "Linux", "Nginx", "Prometheus", "Grafana", "Datadog",
    "TensorFlow", "PyTorch", "scikit-learn", "Pandas", "NumPy", "LangChain", "OpenAI", "LLM", "NLP",
    "Machine Learning", "Deep Learning", "Computer Vision", "Tauri", "Electron", "Flutter", "Android", "iOS",
    "Git", "Jira", "Figma", "Microservices", "Serverless", "Lambda",
)
_CASE_SENSITIVE = {"Go", "REST", "LLM", "NLP", "Git", "Spring", "Express", "Lambda"}


def _term_pattern(term: str) -> re.Pattern[str]:
    flags = 0 if term in _CASE_SENSITIVE else re.IGNORECASE
    return re.compile(rf"(?<![\w+#.]){re.escape(term)}(?![\w+#]|\.\w)", flags)


_TERM_PATTERNS = [(t, _term_pattern(t)) for t in TECH_TERMS]

_TITLE_WORDS = re.compile(
    r"\b(engineer|developer|programmer|manager|lead|intern|analyst|architect|consultant|designer|scientist|"
    r"director|head|officer|specialist|administrator|founder|co-founder|associate|sde|swe|devops|sre|cto|ceo|"
    r"vp|president|researcher|technician|tester|qa|trainee|fellow|assistant|freelancer?)\b",
    re.IGNORECASE,
)
_DEGREE = re.compile(
    r"\b(bachelor|master|b\.?\s?tech|m\.?\s?tech|b\.?\s?e\b|m\.?\s?e\b|b\.?\s?sc?|m\.?\s?sc?|b\.?\s?a\b|m\.?\s?a\b|"
    r"mba|bca|mca|ph\.?\s?d|doctorate|diploma|associate'?s?|high school|secondary|hsc|ssc|a-levels|degree)",
    re.IGNORECASE,
)
_INSTITUTION = re.compile(r"\b(university|college|institute|school|academy|polytechnic|iit|nit|iiit|bits)\b", re.IGNORECASE)

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE = rf"(?:{_MONTH}\s*'?\d{{2,4}}|\d{{1,2}}\s*/\s*\d{{2,4}}|(?:19|20)\d{{2}})"
_RANGE = re.compile(rf"({_DATE})\s*(?:-|–|—|to|until)\s*({_DATE}|present|current|now|today|ongoing)", re.IGNORECASE)
_SINGLE_DATE = re.compile(rf"\b{_DATE}\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")

_BULLET = re.compile(r"^\s*(?:[-•*▪●◦‣·➢➤►■□✓✔o]|\d{1,2}[.)])\s+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")
_URL = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|io|dev|me|in|org|net|app)(?:/\S*)?\b", re.IGNORECASE)
_PROFILE_HINT = re.compile(r"\b(linkedin|github|gitlab|portfolio|twitter|leetcode)\b", re.IGNORECASE)
_TECH_PREFIX = re.compile(r"^(?:tech(?:nologies|nology)?(?:\s+stack)?|stack|built\s+with|tools(?:\s+used)?|skills)\s*[:\-–]\s*", re.IGNORECASE)
_SEP = re.compile(r"\s+(?:\||–|—|-|@|at)\s+|\s*\|\s*|,\s+")


# ── helpers ─────────────────────────────────────────────────────────────────

def _is_phone(m: re.Match[str] | None) -> bool:
    # ≥ 9 digits: phone numbers, not date ranges like "2020 - 2022" or "06/2018 - 12/2020".
    return bool(m) and sum(c.isdigit() for c in m.group()) >= 9 and not _RANGE.search(m.group())


def is_contact_line(line: str) -> bool:
    return bool(_EMAIL.search(line) or _URL.search(line) or _PROFILE_HINT.search(line)
                or (_is_phone(_PHONE.search(line)) and len(re.sub(r"[\d\s().+-]", "", line)) < 12))


def redact_contact(text: str) -> str:
    """Remove emails, phone numbers and links (for the raw-text fallback)."""
    text = _EMAIL.sub("[email]", text)
    text = _URL.sub("[link]", text)
    return _PHONE.sub(lambda m: "[phone]" if _is_phone(m) else m.group(), text)


def _heading(line: str) -> str | None:
    s = line.strip()
    if not s or len(s) > 48 or _BULLET.match(s):
        return None
    norm = re.sub(r"[^a-z& ]", " ", s.lower()).replace("&", " and ")
    norm = re.sub(r"\s+", " ", norm).strip()
    return _HEADINGS.get(norm)


def _dedupe(items: list[str], limit: int) -> list[str]:
    seen, out = set(), []
    for it in items:
        it = it.strip(" .;:-–—\t")
        key = it.lower()
        if it and key not in seen:
            seen.add(key)
            out.append(it)
    return out[:limit]


def find_technologies(text: str) -> list[str]:
    found = [(m.start(), term) for term, pat in _TERM_PATTERNS if (m := pat.search(text))]
    # "React Native" also matches "React" — keep both; they're both true.
    return [t for _, t in sorted(found)]


def _strip_bullet(line: str) -> str:
    return _BULLET.sub("", line).strip()


@dataclass
class _Block:
    head: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    has_range: bool = False


def _blocks(lines: list[str]) -> list[_Block]:
    """Group a section into entries: header lines followed by bullet points.

    A new entry starts at a non-bullet line that follows bullets, or at a
    second date range. Lowercase-initial lines continue the previous line
    (PDF extraction wraps long bullets).
    """
    blocks: list[_Block] = []
    cur: _Block | None = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        is_bullet = bool(_BULLET.match(line))
        has_range = bool(_RANGE.search(line))
        if not is_bullet and cur and line[0].islower():
            target = cur.bullets if cur.bullets else cur.head
            target[-1] = f"{target[-1]} {line}"
            continue
        new = cur is None or (not is_bullet and bool(cur.bullets)) or (has_range and cur.has_range)
        if new:
            nxt = _Block()
            # A title line just above the second date belongs to the new entry.
            if cur and has_range and cur.has_range and not cur.bullets and len(cur.head) > 1 and _short(cur.head[-1]):
                nxt.head.append(cur.head.pop())
            cur = nxt
            blocks.append(cur)
        if is_bullet:
            cur.bullets.append(_strip_bullet(line))
        elif not _short(line) and cur.head:
            cur.bullets.append(line)  # a prose sentence under a header reads as a highlight
        else:
            cur.head.append(line)
        cur.has_range = cur.has_range or has_range
    return blocks


def _short(line: str) -> bool:
    return len(line.split()) <= 12 and not line.rstrip().endswith(".")


def _take_range(lines: list[str]) -> tuple[str, str, list[str]]:
    start = end = ""
    rest = []
    for ln in lines:
        m = _RANGE.search(ln) if not start else None
        if m:
            start, end = m.group(1).strip(), m.group(2).strip()
            ln = (ln[: m.start()] + " " + ln[m.end():])
            ln = re.sub(r"\(\s*\)", "", ln)
            ln = re.sub(r"[\s|,–—(-]+$", "", re.sub(r"^[\s|,–—)-]+", "", ln))
        ln = ln.strip()
        if ln:
            rest.append(ln)
    if end.lower() in ("current", "now", "today", "ongoing"):
        end = "Present"
    elif end.lower() == "present":
        end = "Present"
    return start, end, rest


def _split_title_company(parts: list[str]) -> tuple[str, str]:
    pieces: list[str] = []
    for p in parts:
        if is_contact_line(p):
            continue
        pieces.extend(x.strip() for x in _SEP.split(p) if x and x.strip())
    pieces = [p for p in pieces if not _SINGLE_DATE.fullmatch(p)]
    if not pieces:
        return "", ""
    titled = [p for p in pieces if _TITLE_WORDS.search(p)]
    title = titled[0] if titled else pieces[0]
    others = [p for p in pieces if p is not title]
    # Skip trailing locations like "Remote" / "Bengaluru, India" when we can.
    company = next((p for p in others if p.lower() not in ("remote", "hybrid", "onsite", "on-site")), "")
    return title, company


# ── sections ────────────────────────────────────────────────────────────────

def _experience(lines: list[str]) -> list[Experience]:
    out = []
    for b in _blocks(lines):
        start, end, head = _take_range(b.head)
        if not head and not b.bullets:
            continue
        title, company = _split_title_company(head[:2])
        extra = [h for h in head[2:] if not is_contact_line(h)]
        out.append(Experience(title=title[:300], company=company[:300], start=start, end=end,
                              highlights=_dedupe(extra + b.bullets, 30)))
    return out[:40]


def _projects(lines: list[str]) -> list[Project]:
    out = []
    for b in _blocks(lines):
        _, _, head = _take_range(b.head)
        if not head:
            if out and b.bullets:  # stray bullets belong to the previous project
                out[-1].highlights = _dedupe(out[-1].highlights + b.bullets, 30)
            continue
        first = head[0]
        techs: list[str] = []
        m = re.match(r"^(.*?)\s*(?:\||–|—|\s-\s|:)\s*(.+)$", first)
        if m and ("," in m.group(2) or find_technologies(m.group(2))):
            first, techs = m.group(1), [t.strip() for t in re.split(r"[,;/|]", m.group(2)) if t.strip()]
        paren = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", first)
        if paren and ("," in paren.group(2) or find_technologies(paren.group(2))):
            first = paren.group(1)
            techs += [t.strip() for t in paren.group(2).split(",") if t.strip()]
        desc, highlights = [], []
        for ln in head[1:] + b.bullets:
            if _TECH_PREFIX.match(ln):
                techs += [t.strip() for t in re.split(r"[,;|]", _TECH_PREFIX.sub("", ln)) if t.strip()]
            elif is_contact_line(ln) and len(ln.split()) <= 4:
                continue  # a bare repo link
            elif ln in head:
                desc.append(ln)
            else:
                highlights.append(ln)
        if not desc and highlights:
            desc.append(highlights.pop(0))
        block_text = " ".join(head + b.bullets)
        techs = _dedupe(techs + find_technologies(block_text), 40)
        out.append(Project(name=first.strip()[:300], description=" ".join(desc)[:2000], technologies=techs,
                           highlights=_dedupe(highlights, 30)))
    return out[:40]


def _skills(lines: list[str]) -> list[str]:
    items: list[str] = []
    for ln in lines:
        ln = _strip_bullet(ln)
        if ":" in ln and len(ln.split(":", 1)[0].split()) <= 4:
            ln = ln.split(":", 1)[1]  # "Languages: Python, Go" → the list
        items += [x for x in re.split(r"\s*[,|;•·]\s*|\s{3,}", ln) if 0 < len(x) <= 40 and len(x.split()) <= 5]
    return items


def _education(lines: list[str]) -> list[Education]:
    out: list[Education] = []
    cur: Education | None = None

    def ensure(field_name: str) -> Education:
        nonlocal cur
        if cur is None or getattr(cur, field_name):
            cur = Education()
            out.append(cur)
        return cur

    for raw in lines:
        ln = _strip_bullet(raw)
        if not ln or is_contact_line(ln):
            continue
        years = _YEAR.findall(ln)
        text = _RANGE.sub("", ln)
        text = re.sub(r"[\s|,–—()-]+$", "", _YEAR.sub("", text)).strip(" ,|–—-")
        for part in [p.strip() for p in re.split(r"\s*[|–—]\s*|,\s+|\s{3,}", text) if p.strip()] or [""]:
            if _INSTITUTION.search(part) and not _DEGREE.match(part):
                ensure("institution").institution = part[:300]
            elif _DEGREE.search(part):
                ensure("degree").degree = part[:300]
        if years:
            (cur or ensure("year")).year = years[-1]
    return [e for e in out if e.institution or e.degree][:20]


# ── entry point ─────────────────────────────────────────────────────────────

def parse_resume(text: str) -> ResumeProfile:
    sections: dict[str, list[str]] = {"preamble": []}
    current = "preamble"
    for raw in text.splitlines():
        line = raw.strip()
        key = _heading(line)
        if key:
            current = key
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)

    pre = [ln for ln in sections["preamble"] if ln and not is_contact_line(ln)]
    name = headline = ""
    word = r"[A-ZÀ-Þ][A-Za-zÀ-ÿ.'’-]*"
    if pre and re.fullmatch(rf"{word}(?: {word}){{1,4}}", pre[0]) and not _heading(pre[0]) \
            and not _TITLE_WORDS.search(pre[0]):
        name = pre.pop(0)
    if pre and _short(pre[0]):
        headline = pre.pop(0).strip(" |")

    summary_lines = [ln for ln in sections.get("summary", []) if ln and not is_contact_line(ln)]
    if not summary_lines and len(sections) > 1:
        summary_lines = [ln for ln in pre if not _short(ln)]  # an unheaded intro paragraph
    summary = re.sub(r"\s+", " ", " ".join(_strip_bullet(x) for x in summary_lines)).strip()

    additional = "\n".join(ln for ln in sections.get("additional", []) if ln)

    skills = _skills(sections.get("skills", []))
    skills = _dedupe(skills + find_technologies(text), 150)

    certs = _dedupe([_strip_bullet(x) for x in sections.get("certifications", []) if x.strip()], 40)

    return ResumeProfile(
        name=name[:120],
        headline=headline[:300],
        summary=summary[:4000],
        skills=skills,
        experience=_experience(sections.get("experience", [])),
        projects=_projects(sections.get("projects", [])),
        education=_education(sections.get("education", [])),
        certifications=certs,
        additional=additional[:6000],
    )
