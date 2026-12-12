"""Local clinician workspace for breast imaging report review; no diagnostic model."""
from __future__ import annotations
import pandas as pd
import streamlit as st
from report_companion.casework import (build_case_brief, compare_report_sections, read_case_context_csv, report_structure_check)
from report_companion.reader import GLOSSARY, clinician_questions, extract_document, parse_report

st.set_page_config(page_title="Breast Imaging Case Review", page_icon="🩻", layout="wide")
st.markdown("""
<style>
.stApp{background:#f3f7fb;color:#172b40}[data-testid="stMainBlockContainer"]{max-width:1340px;padding-top:1.3rem}
.hero{padding:1.8rem 2rem;border-radius:22px;background:radial-gradient(circle at 87% 14%,#53c7c322,transparent 28%),linear-gradient(115deg,#12283f,#14566c 65%,#087e83);color:#fff;margin-bottom:1rem}
.hero h1{color:#fff;font-size:2.25rem;margin:.25rem 0}.hero p{color:#dceef2;max-width:900px}
.notice{padding:14px 17px;border:1px solid #efce91;border-left:4px solid #d28a20;background:#fff8e9;border-radius:10px;color:#59431f;line-height:1.55}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><div>BREAST IMAGING · CLINICIAN CASE REVIEW</div><h1>Prepare a clear report discussion</h1><p>Bring together pseudonymized case context, the radiologist’s current report, an optional prior report, and your own clinician-authored assessment and plan.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="notice"><b>Clinical boundary:</b> The app extracts report text, checks for familiar report headings, and compares wording with an earlier report. It does not read scan images, classify findings as normal or abnormal, diagnose, estimate cancer risk, or recommend treatment. All case interpretation and care decisions remain yours. Check every extracted phrase against the signed report.</div>', unsafe_allow_html=True)
with st.expander("Privacy and intended use", expanded=True):
    st.write("Run on a clinic-approved local computer at localhost. Files are processed in memory and not saved by this app or sent to an AI service. Use a pseudonymous case code; do not include names, medical record numbers, contact information, or dates of birth in the case CSV. This prototype is not an approved clinical record system. Follow your institution's privacy/security rules and confirm local processing is permitted before using patient data.")

if "case_reset" not in st.session_state: st.session_state.case_reset = 0
reset_key = st.session_state.case_reset
st.subheader("1 · Case context and current imaging report")
case_csv = st.file_uploader("Optional one-patient context CSV", type=["csv"], key=f"case_csv_{reset_key}", help="One row: case_code, age, exam_date, reported_symptoms, relevant_history. Use a pseudonymous code.")
modality = st.radio("Current report type", ["Mammogram", "Breast ultrasound", "Breast MRI", "Combined / other breast imaging"], horizontal=True, key=f"modality_{reset_key}")
current_col, prior_col = st.columns(2)
with current_col:
    st.markdown("#### Current signed report")
    current_upload = st.file_uploader("Current report · PDF, DOCX, TXT", type=["pdf", "docx", "txt"], key=f"current_upload_{reset_key}")
    current_paste = st.text_area("Or paste current report text", height=140, key=f"current_paste_{reset_key}")
with prior_col:
    st.markdown("#### Earlier report (optional)")
    prior_modality = st.selectbox("Earlier report type", ["Mammogram", "Breast ultrasound", "Breast MRI", "Combined / other breast imaging"], key=f"prior_modality_{reset_key}")
    prior_upload = st.file_uploader("Earlier report · PDF, DOCX, TXT", type=["pdf", "docx", "txt"], key=f"prior_upload_{reset_key}")
    prior_paste = st.text_area("Or paste earlier report text", height=140, key=f"prior_paste_{reset_key}")

has_current = bool(current_upload or current_paste.strip())
if st.button("Prepare clinician review brief", type="primary", disabled=not has_current, key=f"prepare_case_{reset_key}"):
    try:
        case = read_case_context_csv(case_csv.getvalue()) if case_csv else {}
        current_text = current_paste.strip() if current_paste.strip() else extract_document(current_upload.name, current_upload.getvalue())
        current_summary = parse_report(current_text)
        prior_summary = None
        if prior_upload or prior_paste.strip():
            prior_text = prior_paste.strip() if prior_paste.strip() else extract_document(prior_upload.name, prior_upload.getvalue())
            prior_summary = parse_report(prior_text)
        st.session_state.case_review = {"case": case, "modality": modality, "current": current_summary, "prior": prior_summary,
                                        "prior_modality": prior_modality if prior_summary else None}
        st.success("Review brief prepared. Verify every extracted phrase against the original signed report.")
    except Exception as exc:
        st.error(f"Could not prepare this case: {exc}")

review = st.session_state.get("case_review")
if review:
    current, prior, case = review["current"], review["prior"], review["case"]
    st.divider(); st.subheader("2 · Encounter overview")
    metrics = st.columns(4)
    metrics[0].metric("Case code", case.get("case_code", "Not supplied"))
    metrics[1].metric("Age", case.get("age", "Not supplied"))
    metrics[2].metric("Current modality", review["modality"])
    metrics[3].metric("Prior report", review["prior_modality"] if prior else "Not supplied")
    if case.get("exam_date"): st.markdown(f"**Exam date (as supplied):** {case['exam_date']}")
    if case.get("reported_symptoms"): st.markdown(f"**Reported symptoms (as supplied):** {case['reported_symptoms']}")
    if case.get("relevant_history"): st.markdown(f"**Relevant history (as supplied):** {case['relevant_history']}")

    st.subheader("3 · Report structure check")
    st.caption("Checks whether common headings were detected in selectable text. ‘Not detected’ may reflect a different template or extraction issue; it does not mean a report is clinically incomplete or abnormal.")
    st.dataframe(pd.DataFrame(report_structure_check(current)), width="stretch", hide_index=True)

    st.subheader("4 · Radiologist report wording")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Current report")
        if current.birads_mentions:
            st.metric("BI-RADS phrase detected", ", ".join(current.birads_mentions))
            st.caption("Copied from source text; the app does not assign a category or interpret it for this patient.")
        for key in ("findings", "impression", "conclusion", "assessment", "recommendation", "recommendations", "management", "follow up", "follow-up"):
            if current.sections.get(key):
                st.markdown(f"**{key.title()} (as written)**"); st.info(current.sections[key])
        if not current.sections: st.warning("No standard section headings detected. Review the original report text.")
    with b:
        st.markdown("#### Earlier report")
        if prior:
            for key in ("findings", "impression", "conclusion", "assessment", "recommendation", "recommendations", "management", "follow up", "follow-up"):
                if prior.sections.get(key): st.markdown(f"**{key.title()} (as written)**\n\n{prior.sections[key]}")
        else: st.caption("No earlier report was added.")
    if prior:
        st.markdown("#### Literal section-to-section wording comparison")
        comparison = compare_report_sections(current, prior)
        if comparison: st.dataframe(pd.DataFrame(comparison), width="stretch", hide_index=True)
        else: st.info("No matching sections detected in both reports.")
        st.caption("Text differences do not establish improvement, worsening, or clinical significance. Confirm dates, modality, technique, and images before drawing conclusions.")

    st.subheader("5 · Conversation support")
    for key, title in (("impression", "The radiologist’s stated impression"), ("recommendation", "The report’s stated recommendation")):
        value = current.sections.get(key)
        if value: st.info(f"{title}: {value}")
    for q in clinician_questions(current): st.markdown(f"- {q}")
    if current.terms:
        with st.expander("General notes for terms found in the report"):
            for term in current.terms: st.markdown(f"**{term.title()}** — {GLOSSARY[term]}")
            st.caption("General definitions only; not an interpretation of this patient's report.")

    st.subheader("6 · Clinician-authored notes")
    st.caption("These fields are written by you; the app does not fill in or endorse a diagnosis or treatment plan.")
    assessment = st.text_area("Your assessment / diagnosis", key=f"clinician_assessment_{reset_key}", height=90)
    plan = st.text_area("Your plan / treatment discussion", key=f"clinician_plan_{reset_key}", height=100)
    patient_explanation = st.text_area("Your patient-facing explanation", key=f"patient_explanation_{reset_key}", height=100)
    brief = build_case_brief(review["modality"], case, current, review["prior_modality"], prior, assessment, plan, patient_explanation)
    st.download_button("Download clinician-reviewed case brief", brief.encode("utf-8"), file_name="breast_imaging_case_brief.txt", mime="text/plain", key=f"download_case_{reset_key}")
    with st.expander("Review extracted current source text"): st.text(current.text)

if st.button("Clear case from this session", key=f"clear_case_{reset_key}"):
    st.session_state.pop("case_review", None)
    st.session_state.case_reset += 1
    st.rerun()
st.divider()
st.caption("Local report organization only · no trained diagnostic model · no accuracy claim · no scan-image analysis · no automated diagnosis or treatment selection. Review the signed source and use your clinical judgment.")
