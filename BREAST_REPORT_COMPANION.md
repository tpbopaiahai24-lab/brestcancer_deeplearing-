# Breast Imaging Case Review

A separate, local-only clinician workspace for the written report from a mammogram, breast ultrasound, or breast MRI. It organizes source text and lets the clinician add case context and their own notes; it does not provide autonomous diagnosis or treatment advice.

## Run

```powershell
.\.venv-dl\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-dl\Scripts\python.exe -m streamlit run report_companion_app.py --server.address 127.0.0.1
```

Use a text-based PDF, DOCX, or TXT report, or paste its text. Scanned PDFs are not OCR-processed. If you transcribe one, review the transcription against the original signed report.

## Optional patient context CSV

Upload exactly one row with a pseudonymous case code. Allowed columns:

```csv
case_code,age,exam_date,reported_symptoms,relevant_history
CASE-017,54,2026-02-03,palpable area,prior imaging noted in chart
```

Do not include names, medical-record numbers, contacts, dates of birth, or other direct identifiers. The parser rejects columns outside this list. Follow institutional authorization and privacy rules even when using a pseudonym.

## Workflow

1. Select the current report modality and load the current report.
2. Optionally upload or paste a prior report for the same case.
3. Review extracted report sections and a checklist of commonly used report headings.
4. Compare Findings, Impression, and Recommendation wording literally between current and prior reports.
5. Enter your own assessment, plan, and patient-facing explanation; these entries are labeled as clinician-authored.
6. Download a draft case brief containing user-supplied context, extracted report excerpts, literal text comparisons, and your clinician-entered notes.

The structure checklist only says whether a heading was detected in extracted text. A missing heading can reflect a different report template or text-extraction issue; it is not a judgment that the exam or report is abnormal. Prior/current wording differences are not a determination of clinical progression. Confirm dates, modality, technique, images, and context yourself.

## Data handling

Uploads are read in memory and are not written to disk or transmitted to an AI service by this app. The generated case brief is downloaded only when the user chooses. The app does not maintain a patient database and is not an approved electronic medical record. Run only on a clinic-approved local computer and do not use the public Streamlit demo for patient information.

## Limits

This version uses deterministic section matching; it has no trained model and no claimed clinical accuracy. It does not read scan images, classify findings as normal/abnormal, infer disease, estimate cancer risk, choose a diagnosis, or generate treatment. The “BI-RADS detected” value is copied from text only. Clinician-entered assessment and plan fields are user input, not model output.

Breast imaging reports use standardized terminology, assessment, and management recommendations; see the [ACR BI-RADS overview](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS) and [RadiologyInfo’s guide to breast imaging reports](https://www.radiologyinfo.org/en/info/article-breast-imaging-report). The app does not reproduce the proprietary BI-RADS Atlas or decide what a category means for an individual.

This is a prototype, not a regulated clinical product. Clinical deployment would require institution-level privacy/security review, clinician workflow testing, external validation for any predictive claims, and regulatory assessment ([FDA clinical decision-support guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software)).
