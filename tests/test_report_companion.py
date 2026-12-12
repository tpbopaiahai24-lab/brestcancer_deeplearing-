"""Tests for the separate breast report text companion."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_companion.reader import extract_document, parse_report, clinician_questions


class ReportReaderTests(unittest.TestCase):
    def test_extracts_report_sections_and_detects_written_birads_without_inference(self):
        text = ("Indication: screening.\nComparison: prior study available.\n"
                "Findings: Scattered fibroglandular density. No suspicious mass.\n"
                "Impression: BI-RADS Category 2. Benign finding.\n"
                "Recommendation: Continue routine screening.")
        parsed = parse_report(text)
        self.assertIn("findings", parsed.sections)
        self.assertIn("impression", parsed.sections)
        self.assertIn("Recommendation".lower(), parsed.sections)
        self.assertEqual(parsed.birads_mentions, ["2"])
        self.assertIn("density", parsed.terms)
        self.assertIn("Recommendation: Continue routine screening.", parsed.text)

    def test_questions_address_missing_report_context(self):
        questions = clinician_questions(parse_report("Findings: A described area is present."))
        self.assertTrue(any("impression" in q.lower() for q in questions))
        self.assertTrue(any("follow-up" in q.lower() for q in questions))
        self.assertTrue(any("earlier" in q.lower() for q in questions))

    def test_extracts_text_file_in_memory(self):
        source = "Findings: No focal abnormality. Impression: See signed report for full assessment."
        self.assertEqual(extract_document("report.txt", source.encode("utf-8")), source)

    def test_rejects_unsupported_file_type(self):
        with self.assertRaisesRegex(ValueError, "text-based PDF"):
            extract_document("scan.png", b"some bytes")


if __name__ == "__main__":
    unittest.main()
