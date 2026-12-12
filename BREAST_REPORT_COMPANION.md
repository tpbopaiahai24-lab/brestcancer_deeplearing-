# Breast Imaging Report Companion

A separate, local-only helper for the **written report** from a mammogram, breast ultrasound, or breast MRI.

## Run it

```powershell
.\.venv-dl\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-dl\Scripts\python.exe -m streamlit run report_companion_app.py --server.address 127.0.0.1
```

Use a text-based PDF, DOCX, or TXT report, or paste its text. Scanned PDFs are not OCR-processed. If text must be transcribed, review it against the original signed report. Files are read in memory, are not written to disk by this app, and are not sent to an AI service. Keep the app on localhost and follow institutional privacy rules. Do not upload identifiable reports to the public Streamlit demo.

## What it shows

- Report headings the parser recognizes, such as Findings, Impression, Assessment, and Recommendation.
- BI-RADS phrases detected in the source text, without assigning a category.
- A small, fixed glossary of common terms that occur in the source text.
- General questions users may want to ask their clinician.

The tool does not view mammogram, ultrasound, or MRI pixels. It does not provide a new diagnosis, estimate cancer risk, recommend biopsy or treatment, or tell a user to delay care. A BI-RADS phrase or management step shown in the app is only an excerpt from the uploaded report and should be checked against the full signed report and discussed with the treating clinician.

## Why it is not advertised as an AI model

This version uses deterministic text extraction and section matching. It has no trained model and no claimed medical accuracy. No labeled report dataset with clinician-reviewed annotations or external validation was provided. It should not be made to produce diagnosis or treatment outputs by training it on a small or unverified dataset.

Breast imaging reports use standardized terminology and assessment/management sections; see the [ACR BI-RADS overview](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS) and [RadiologyInfo’s guide to breast imaging reports](https://www.radiologyinfo.org/en/info/article-breast-imaging-report). This app does not reproduce the proprietary BI-RADS Atlas or determine what a category means for an individual.

This is a software prototype, not a regulated medical device or clinical decision-support product. FDA guidance distinguishes report summarization from software that analyzes images or provides diagnostic/treatment outputs; intended use and implementation matter. Any clinical deployment would need appropriate governance, validation, privacy/security review, clinician involvement, and regulatory assessment ([FDA Clinical Decision Support Software guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software)).
