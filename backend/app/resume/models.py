"""The structured resume profile the user can review and edit.

Contact details (email, phone, address, profile links) are deliberately not
part of the model: they're never needed for interview answers, so they are
never extracted and can never be sent to a provider.
"""

from __future__ import annotations

from pydantic import Field

from ..settings import Model

Short = Field(default="", max_length=300)


class Experience(Model):
    title: str = Short
    company: str = Short
    start: str = Field(default="", max_length=40)
    end: str = Field(default="", max_length=40)
    highlights: list[str] = Field(default_factory=list, max_length=30)


class Project(Model):
    name: str = Short
    description: str = Field(default="", max_length=2000)
    technologies: list[str] = Field(default_factory=list, max_length=40)
    highlights: list[str] = Field(default_factory=list, max_length=30)


class Education(Model):
    institution: str = Short
    degree: str = Short
    year: str = Field(default="", max_length=40)


class ResumeProfile(Model):
    name: str = Field(default="", max_length=120)
    headline: str = Short
    summary: str = Field(default="", max_length=4000)
    skills: list[str] = Field(default_factory=list, max_length=150)
    experience: list[Experience] = Field(default_factory=list, max_length=40)
    projects: list[Project] = Field(default_factory=list, max_length=40)
    education: list[Education] = Field(default_factory=list, max_length=20)
    certifications: list[str] = Field(default_factory=list, max_length=40)
    # Anything under headings we don't model (awards, publications, languages…).
    additional: str = Field(default="", max_length=6000)

    def is_empty(self) -> bool:
        return not (self.summary or self.skills or self.experience or self.projects or self.education
                    or self.certifications or self.additional or self.headline)

    def is_substantial(self) -> bool:
        """Did extraction find enough structure to stand in for the raw text?"""
        return bool(self.experience or self.projects)
