"""Extract and organize text from breast imaging reports without making a diagnosis."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath
import io
import re

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 40
SECTION_NAMES = (
    "indication", "clinical history", "technique", "comparison", "findings",
    "impression", "conclusion", "assessment", "recommendation", "recommendations",
    "management", "follow-up", "follow up",
)
HEADER = re.compile(r"^\s*(" + "|".join(re.escape(x) for x in SECTION_NAMES) + r")\s*:?\s*(.*)$", re.I)
BIRADS = re.compile(r"\bBI\s*-?\s*RADS?\s*(?:category|assessment)?\s*[:#\- ]*([0-6](?:[ABC])?)\b", re.I)


@dataclass
class ReportSummary:
    text: str
    sections: dict[str, str]
    birads_mentions: list[str]
    terms: list[str]


GLOSSARY = {
    "asymmetry": "An area that looks different from the surrounding tissue or the other breast on the images. Its significance depends on the complete imaging assessment.",
    "calcification": "A small calcium deposit seen on imaging. The radiologist considers its pattern and distribution when describing it.",
    "enhancement": "On contrast-enhanced MRI, tissue that becomes brighter after contrast. The report’s full description and assessment provide the context.",
    "mass": "A defined area of tissue described on imaging. The report may give its size, shape, location, and other features.",
    "cyst": "A fluid-containing sac. The report’s description determines how the radiologist characterizes it.",
    "lymph node": "A small structure of the immune system. Imaging reports may describe its appearance or size.",
    "density": "A description of the relative amounts of dense and fatty tissue on a mammogram; it is not itself a diagnosis.",
}


def extract_document(filename: str, file_bytes: bytes) -> str:
    """Extract selectable text locally from TXT, PDF, or DOCX; never writes the upload to disk."""
    if not file_bytes:
        raise ValueError("The selected file is empty.")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise ValueError("Files must be 20 MB or smaller.")
    suffix = PurePath(filename).suffix.lower()
    try:
        if suffix == ".txt":
            try:
                text = file_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = file_bytes.decode("cp1252")
        elif suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes), strict=False)
            if len(reader.pages) > MAX_PDF_PAGES:
                raise ValueError(f"PDF has {len(reader.pages)} pages; the limit is {MAX_PDF_PAGES}.")
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif suffix == ".docx":
            from docx import Document
            document = Document(io.BytesIO(file_bytes))
            text = "\n".join(p.text for p in document.paragraphs)
            for table in document.tables:
                text += "\n" + "\n".join(" | ".join(cell.text for cell in row.cells) for row in table.rows)
        else:
            raise ValueError("Use a text-based PDF, DOCX, or TXT report.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read this report: {exc}") from exc
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) < 30:
        raise ValueError("No readable text was found. This may be a scanned PDF. Paste its report text below, or use a local OCR tool and review the transcription carefully.")
    return text


def parse_report(text: str) -> ReportSummary:
    """Split explicit radiology sections and detect phrases, without predicting missing values."""
    source = (text or "").replace("\r", "\n")
    # Some exported reports put a heading mid-line; put known headings onto their own lines.
    source = re.sub(r"\s+(?=(?:" + "|".join(re.escape(x) for x in SECTION_NAMES) + r")\s*:)", "\n", source, flags=re.I)
    sections: dict[str, list[str]] = {}
    active = None
    for line in source.splitlines():
        match = HEADER.match(line)
        if match:
            key = match.group(1).lower().replace("-", " ")
            active = key
            sections.setdefault(key, [])
            if match.group(2).strip():
                sections[key].append(match.group(2).strip())
        elif active and line.strip():
            sections[active].append(line.strip())
    cleaned = {name: " ".join(lines).strip() for name, lines in sections.items() if " ".join(lines).strip()}
    mentions = list(dict.fromkeys(m.group(1).upper() for m in BIRADS.finditer(source)))
    lower = source.lower()
    terms = [term for term in GLOSSARY if re.search(r"\b" + re.escape(term) + r"\b", lower)]
    return ReportSummary(source.strip(), cleaned, mentions, terms)


def clinician_questions(summary: ReportSummary) -> list[str]:
    """Offer general questions about the report, not a treatment recommendation."""
    questions = []
    if not any(k in summary.sections for k in ("impression", "conclusion", "assessment")):
        questions.append("Could you explain the radiologist’s final impression or assessment?")
    if not any(k.startswith("recommendation") or k == "management" or k.startswith("follow up") for k in summary.sections):
        questions.append("Does the report specify any follow-up, and when should I expect to hear about it?")
    if "comparison" not in summary.sections:
        questions.append("Were earlier breast imaging studies available and compared with this exam?")
    questions.append("What questions should I bring to my clinician when we review this report?")
    return questions
