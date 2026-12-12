"""Tests for local PDF and DOCX report parsing."""
from __future__ import annotations
import io
import sys
import unittest
from pathlib import Path
from docx import Document
from pypdf import PdfWriter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_companion.reader import extract_document


class ReportDocumentTests(unittest.TestCase):
    def test_extracts_docx_report_text(self):
        doc = Document()
        doc.add_paragraph("Findings: No focal abnormality. Impression: Follow-up per your clinician.")
        payload = io.BytesIO()
        doc.save(payload)
        self.assertIn("Impression", extract_document("report.docx", payload.getvalue()))

    def test_scanned_or_textless_pdf_gets_clear_message(self):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        payload = io.BytesIO()
        writer.write(payload)
        with self.assertRaisesRegex(ValueError, "scanned PDF"):
            extract_document("scan.pdf", payload.getvalue())


if __name__ == "__main__":
    unittest.main()
