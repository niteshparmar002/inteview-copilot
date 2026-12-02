"""Single choke-point for "may this content leave the machine?".

Every provider adapter MUST call `assert_may_send` before transmitting
transcripts, questions, resumes or any other interview content.
"""

from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

from .settings import Settings


class ConsentRequired(PermissionError):
    pass


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if host in ("localhost",) or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_cloud(settings: Settings, provider: str) -> bool:
    if provider == "openai":
        return True
    if provider == "ollama":
        # A remote Ollama server is still "off this machine".
        return not is_local_url(settings.ai.ollama.base_url)
    return True  # unknown providers are treated as cloud


def may_send_resume(settings: Settings, provider: str) -> bool:
    """Resume content needs its own opt-in on top of general cloud consent."""
    if not is_cloud(settings, provider):
        return True
    return settings.privacy.cloud_consent and settings.privacy.resume_cloud_consent


def assert_may_send(settings: Settings, provider: str, *, resume: bool = False) -> None:
    if is_cloud(settings, provider) and not settings.privacy.cloud_consent:
        raise ConsentRequired(
            f"Sending interview content to '{provider}' requires cloud consent. "
            "Enable it in General Settings → Privacy."
        )
    if resume and not may_send_resume(settings, provider):
        raise ConsentRequired(
            f"Sending your resume to '{provider}' requires separate resume consent. "
            "Enable \"Share my resume with cloud AI\" in General Settings → Privacy, or use a local provider."
        )


# Shown verbatim in the UI so the explanation and the enforcement never drift.
CLOUD_DISCLOSURE = (
    "When a cloud provider is selected and you have consented, Interview Copilot sends: "
    "the detected interview question, recent transcript text needed for context, and any "
    "job description and notes you added. Your resume is only sent if you also turn on "
    "resume sharing. It never sends raw audio. Requests go "
    "directly from this computer to the provider using your own API key and are subject "
    "to that provider's data policies. Local providers (Ollama on this machine) and local "
    "transcription send nothing off this device."
)

RESUME_DISCLOSURE = (
    "Your resume is read and structured on this computer. If you allow resume sharing, the "
    "resume details relevant to each request (headline, summary, skills, roles, projects, "
    "education and certifications, as you have reviewed and edited them) are included in "
    "prompts to the cloud provider. Your name, email address, phone number and profile links "
    "are never included. Without this permission, cloud answers are written without your "
    "resume and resume-only tools ask you to switch to a local provider."
)
