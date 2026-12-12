"""Focused tests for clinician case context and report comparisons."""
import unittest
from report_companion.casework import read_case_context_csv, report_structure_check, compare_report_sections, build_case_brief
from report_companion.reader import parse_report

class CaseworkTests(unittest.TestCase):
    def test_pseudonymous_csv_context_and_reject_direct_identifiers(self):
        row=read_case_context_csv(b"case_code,age,exam_date,reported_symptoms\nC-17,54,2026-02-03,palpable area\n")
        self.assertEqual(row["age"],"54")
        with self.assertRaisesRegex(ValueError,"Do not include names"):
            read_case_context_csv(b"case_code,patient_name\nC-17,Jane Doe\n")

    def test_template_status_and_literal_prior_report_comparison(self):
        prior=parse_report("Findings: Stable oval mass. Impression: BI-RADS 3. Recommendation: Six month follow up.")
        current=parse_report("Findings: Mass now described as larger. Impression: BI-RADS 4A. Recommendation: Biopsy may be considered.")
        statuses=report_structure_check(current)
        self.assertEqual(statuses[0]["Status"],"Not detected in extracted text")
        changes=compare_report_sections(current,prior)
        self.assertEqual(len(changes),3)
        self.assertTrue(all(x["Text comparison"]=="Text differs" for x in changes))
        self.assertIn("Mass now described",changes[0]["Current report (as written)"])

    def test_brief_distinguishes_manual_clinician_entries(self):
        report=parse_report("Impression: As stated by radiologist. Recommendation: Follow source report.")
        brief=build_case_brief("Breast MRI",{"case_code":"C-1"},report,None,None,"Clinician note","Clinician plan","Patient discussion text")
        self.assertIn("CLINICIAN-ENTERED ASSESSMENT",brief)
        self.assertIn("RADIOLOGIST REPORT TEXT",brief)
        self.assertIn("not a diagnosis or treatment recommendation",brief)

if __name__=="__main__": unittest.main()
