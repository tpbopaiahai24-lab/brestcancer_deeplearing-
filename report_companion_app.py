"""Separate local-only explainer for written mammography, breast US, and MRI reports."""
from __future__ import annotations
import streamlit as st

from report_companion.reader import GLOSSARY, clinician_questions, extract_document, parse_report

st.set_page_config(page_title="Breast Imaging Report Companion", page_icon="🩻", layout="wide")
st.markdown("""
<style>
.stApp{background:#f3f7fb;color:#172b40}[data-testid="stMainBlockContainer"]{max-width:1280px;padding-top:1.3rem}
.hero{padding:1.8rem 2rem;border-radius:22px;background:radial-gradient(circle at 87% 14%,#53c7c322,transparent 28%),linear-gradient(115deg,#12283f,#14566c 65%,#087e83);color:#fff;margin-bottom:1rem}
.hero h1{color:#fff;font-size:2.25rem;margin:.25rem 0}.hero p{color:#dceef2;max-width:850px}
.notice{padding:14px 17px;border:1px solid #efce91;border-left:4px solid #d28a20;background:#fff8e9;border-radius:10px;color:#59431f;line-height:1.55}
.card{background:white;border:1px solid #e0e8f0;padding:16px 18px;border-radius:14px;margin:.4rem 0 1rem}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><div>BREAST IMAGING · REPORT COMPANION</div><h1>Understand the wording in your report</h1><p>A separate, local tool for mammogram, breast ultrasound, and breast MRI reports. It organizes the report’s own wording and explains a few common terms.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="notice"><b>Important:</b> This tool does not inspect scan images and does not make a diagnosis, cancer-risk estimate, or treatment plan. It repeats and organizes text from the radiologist’s report; it can miss or misread content. Your radiologist or treating clinician interprets the result and recommends care. This app is not a substitute for contacting them.</div>', unsafe_allow_html=True)

with st.expander("Privacy and safe use", expanded=True):
    st.write("Run this app on your own computer using the localhost command in the project guide. Uploaded files are read in memory, are not saved by this app, and are not sent to an AI service. Do not use this upload tool through the public WDBC website. Follow your clinic’s privacy and security rules.")

st.subheader("1 · Choose the report type")
modality = st.radio("Imaging report", ["Mammogram", "Breast ultrasound", "Breast MRI", "Combined / other breast imaging"], horizontal=True)
st.caption(f"Selected: {modality}. This choice labels the page only; it does not change or validate the report’s findings.")

st.subheader("2 · Add the written report")
upload = st.file_uploader("Upload a text-based PDF, DOCX, or TXT report", type=["pdf", "docx", "txt"], help="Maximum 20 MB. Scanned PDFs may not contain selectable text.")
pasted = st.text_area("Or paste report text", height=160, placeholder="Paste the written report here if the PDF is scanned or the upload is unavailable.")

if st.button("Organize report text", type="primary", disabled=not (upload or pasted.strip())):
    try:
        text = pasted.strip() if pasted.strip() else extract_document(upload.name, upload.getvalue())
        summary = parse_report(text)
        st.session_state.report_companion_summary = summary
        st.session_state.report_companion_modality = modality
        st.success("Report text is ready. Review the excerpts against the original signed report.")
    except Exception as exc:
        st.error(f"Could not prepare this report: {exc}")

summary = st.session_state.get("report_companion_summary")
if summary:
    st.divider()
    st.subheader("3 · What the report says")
    st.caption(f"Report type selected: {st.session_state.get('report_companion_modality', modality)}")
    birads_col, section_col = st.columns([1, 2])
    with birads_col:
        st.markdown("#### BI-RADS mention")
        if summary.birads_mentions:
            st.write(", ".join(f"{value}" for value in summary.birads_mentions))
            st.caption("This is copied from a matching phrase in the text; confirm the full assessment in the signed report. The tool does not assign a category.")
        else:
            st.write("No BI-RADS category was detected in the text.")
    with section_col:
        st.markdown("#### Report sections found")
        if summary.sections:
            chosen = [k for k in ("findings", "impression", "conclusion", "assessment", "recommendation", "recommendations", "management", "follow up", "follow-up") if k in summary.sections]
            for key in chosen:
                st.markdown(f"**{key.title()} (as written)**")
                st.info(summary.sections[key])
            other = [k for k in summary.sections if k not in chosen]
            if other:
                with st.expander("Other extracted sections"):
                    for key in other:
                        st.markdown(f"**{key.title()} (as written)**")
                        st.write(summary.sections[key])
        else:
            st.warning("No standard Findings, Impression, Assessment, or Recommendation headings were detected. Check the original report below.")
    st.subheader("4 · Plain-language term notes")
    if summary.terms:
        for term in summary.terms:
            st.markdown(f"**{term.title()}** — {GLOSSARY[term]}")
    else:
        st.write("No glossary terms from this small list were found. The tool does not interpret terms outside the list.")
    st.caption("Term notes are general definitions, not an interpretation of your specific findings. See [RadiologyInfo: How to Read Your Breast Imaging Report](https://www.radiologyinfo.org/en/info/article-breast-imaging-report) and the [National Cancer Institute mammogram guide](https://www.cancer.gov/types/breast/screening/mammograms).")
    st.subheader("5 · Questions you could ask your clinician")
    for question in clinician_questions(summary):
        st.markdown(f"- {question}")
    with st.expander("Review the extracted source text"):
        st.text(summary.text)
    st.warning("The app does not generate a new diagnosis or treatment options. Follow-up text shown above is only the radiologist’s wording. If you are concerned about symptoms or timing, contact your healthcare team.")

st.divider()
st.caption("Report-reading helper only · no model training, no claimed accuracy score, no image analysis, no diagnosis, no treatment advice. BI-RADS is a registered trademark of the American College of Radiology; category meanings can depend on the complete report and clinical context.")
