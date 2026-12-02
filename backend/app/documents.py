"""Extract plain text from an uploaded resume / job description.

Supported: PDF (pypdf), DOCX (stdlib zip + XML), TXT/MD. Everything happens
locally; the original file is not stored — only the extracted text.
"""

from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree

MAX_BYTES = 5 * 1024 * 1024
MAX_CHARS = 60_000

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class DocumentError(ValueError):
    pass


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:MAX_CHARS]


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError("This PDF is password-protected.")
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except DocumentError:
        raise
    except Exception as e:
        raise DocumentError(f"Couldn't read this PDF ({type(e).__name__}).") from e


def _docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            xml = z.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as e:
        raise DocumentError("Couldn't read this Word document.") from e
    root = ElementTree.fromstring(xml)
    paragraphs = []
    for p in root.iter(f"{_W}p"):
        paragraphs.append("".join(t.text or "" for t in p.iter(f"{_W}t")))
    return "\n".join(paragraphs)


def extract_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_BYTES:
        raise DocumentError("File is larger than 5 MB.")
    name = filename.lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        text = _pdf(data)
    elif name.endswith(".docx"):
        text = _docx(data)
    elif name.endswith((".txt", ".md", ".markdown", ".rtf")) or not name.rsplit(".", 1)[-1:]:
        text = data.decode("utf-8", errors="replace")
    else:
        raise DocumentError("Unsupported file type. Use PDF, DOCX or TXT.")
    text = _clean(text)
    if not text:
        raise DocumentError("No text found (scanned PDFs without a text layer aren't supported).")
    return text
