"""Case-context handling and literal report comparison helpers."""
from __future__ import annotations
import csv
import io
from .reader import ReportSummary

ALLOWED_CASE_COLUMNS = {"case_code", "age", "exam_date", "reported_symptoms", "relevant_history"}
REPORT_STRUCTURE = {
    "Clinical indication/history": ("indication", "clinical history"),
    "Technique": ("technique",),
    "Comparison with prior imaging": ("comparison",),
    "Findings": ("findings",),
    "Impression / assessment": ("impression", "conclusion", "assessment"),
    "Recommendation / management": ("recommendation", "recommendations", "management", "follow up", "follow-up"),
}
COMPARISON_SECTIONS = {
    "Findings": ("findings",),
    "Impression": ("impression", "conclusion", "assessment"),
    "Recommendation": ("recommendation", "recommendations", "management", "follow up", "follow-up"),
}


def read_case_context_csv(data: bytes) -> dict[str, str]:
    """Read one-row pseudonymized case context, rejecting direct identifiers/extra fields."""
    if not data or len(data) > 1_000_000:
        raise ValueError("The case CSV must be non-empty and no larger than 1 MB.")
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    except Exception as exc:
        raise ValueError(f"Could not read case details CSV: {exc}") from exc
    if not reader.fieldnames:
        raise ValueError("Case CSV needs a header row.")
    columns = [str(x or "").strip().lower() for x in reader.fieldnames]
    if len(columns) != len(set(columns)):
        raise ValueError("Case CSV has repeated column names.")
    unsupported = set(columns) - ALLOWED_CASE_COLUMNS
    if unsupported:
        raise ValueError("For privacy, this local tool accepts only case_code, age, exam_date, reported_symptoms, and relevant_history. Do not include names, medical record numbers, contact details, or dates of birth.")
    if "case_code" not in columns:
        raise ValueError("Case CSV must contain a pseudonymous case_code column.")
    rows = list(reader)
    if len(rows) != 1:
        raise ValueError("Provide exactly one case per CSV file.")
    row = {str(k).strip().lower(): str(v or "").strip() for k, v in rows[0].items() if k is not None}
    if not row.get("case_code"):
        raise ValueError("case_code cannot be blank.")
    if row.get("age"):
        try:
            age = int(row["age"])
        except ValueError as exc:
            raise ValueError("Age must be a whole number of years.") from exc
        if age < 0 or age > 120:
            raise ValueError("Age must be between 0 and 120.")
        row["age"] = str(age)
    return row


def report_structure_check(summary: ReportSummary) -> list[dict[str, str]]:
    found = set(summary.sections)
    return [{"Section": label, "Status": "Detected" if any(a in found for a in aliases) else "Not detected in extracted text"}
            for label, aliases in REPORT_STRUCTURE.items()]


def compare_report_sections(current: ReportSummary, prior: ReportSummary | None) -> list[dict[str, str]]:
    """Compare quoted section text literally; make no claim about clinical change or severity."""
    if prior is None:
        return []
    rows = []
    for label, aliases in COMPARISON_SECTIONS.items():
        new_text = next((current.sections[a] for a in aliases if a in current.sections), "")
        old_text = next((prior.sections[a] for a in aliases if a in prior.sections), "")
        if not old_text and not new_text:
            continue
        rows.append({"Section": label, "Text comparison": "Text differs" if old_text.strip() != new_text.strip() else "Text matches",
                     "Earlier report (as written)": old_text or "Not detected",
                     "Current report (as written)": new_text or "Not detected"})
    return rows


def build_case_brief(modality: str, case: dict[str, str], current: ReportSummary,
                     prior_modality: str | None, prior: ReportSummary | None,
                     clinician_assessment: str = "", clinician_plan: str = "",
                     patient_explanation: str = "") -> str:
    """Create a local handoff document; clinician-authored text stays explicitly attributed."""
    lines = ["BREAST IMAGING CASE REVIEW — DRAFT", "For clinician verification; not a diagnosis or treatment recommendation.", "",
             f"Current report modality: {modality}"]
    if case.get("case_code"): lines.append(f"Pseudonymous case code: {case['case_code']}")
    if case.get("age"): lines.append(f"Age supplied by clinician: {case['age']}")
    if case.get("exam_date"): lines.append(f"Exam date supplied in case CSV: {case['exam_date']}")
    if case.get("reported_symptoms"): lines.append(f"Reported symptoms supplied in case CSV: {case['reported_symptoms']}")
    if case.get("relevant_history"): lines.append(f"Relevant history supplied in case CSV: {case['relevant_history']}")
    lines.extend(["", "RADIOLOGIST REPORT TEXT (extracted; verify against signed source)"])
    for key, label in (("findings", "Findings"), ("impression", "Impression"), ("conclusion", "Conclusion"),
                       ("assessment", "Assessment"), ("recommendation", "Recommendation"),
                       ("recommendations", "Recommendations"), ("management", "Management"),
                       ("follow up", "Follow-up"), ("follow-up", "Follow-up")):
        if current.sections.get(key): lines.append(f"{label}: {current.sections[key]}")
    if current.birads_mentions: lines.append("BI-RADS phrase(s) detected: " + ", ".join(current.birads_mentions) + " (copied from report text)")
    if prior:
        lines.extend(["", f"EARLIER REPORT TEXT COMPARISON ({prior_modality or 'modality not specified'})"])
        for item in compare_report_sections(current, prior):
            lines.extend([f"{item['Section']} — {item['Text comparison']}",
                          f"Earlier: {item['Earlier report (as written)']}",
                          f"Current: {item['Current report (as written)']}"])
        lines.append("Text differences are not an assessment of clinical progression or significance.")
    if clinician_assessment.strip(): lines.extend(["", "CLINICIAN-ENTERED ASSESSMENT (not generated by this app)", clinician_assessment.strip()])
    if clinician_plan.strip(): lines.extend(["", "CLINICIAN-ENTERED PLAN (not generated by this app)", clinician_plan.strip()])
    if patient_explanation.strip(): lines.extend(["", "CLINICIAN-ENTERED PATIENT EXPLANATION (not generated by this app)", patient_explanation.strip()])
    lines.extend(["", "This document is a draft assembled from user-provided context, source report text, and clearly attributed clinician entries. Review before use; it is not a medical record unless placed in an approved clinical system."])
    return "\n".join(lines)
