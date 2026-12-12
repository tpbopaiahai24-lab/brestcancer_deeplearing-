"""Local-only Streamlit research workspace for breast histopathology images.

Run with: streamlit run histopathology_app.py
Do not expose this application to the public internet or upload identifiable patient data.
"""
from __future__ import annotations
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from histopathology.data import load_manifest_zip, patient_grouped_split
from histopathology.evaluation import (aggregate_patient_probabilities, apply_temperature,
                                      evaluate_patient_predictions, fit_temperature)
from histopathology.prediction import load_prediction_zip
from histopathology.training import gradcam_heatmap, image_embeddings, predict_images, train_image_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "histopathology"
MODEL_DIR = OUT / "models"
METRIC_DIR = OUT / "metrics"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Breast Histology Research Lab", page_icon="🔬", layout="wide")
st.markdown("""
<style>
.stApp{background:#f4f7fb;color:#14283d}[data-testid="stMainBlockContainer"]{max-width:1440px;padding-top:1.5rem}
.hero{padding:2rem 2.2rem;border-radius:22px;background:radial-gradient(circle at 85% 10%,#3ba6a022,transparent 28%),linear-gradient(115deg,#11263d,#14546c 62%,#087c7d);color:#fff;margin-bottom:1rem}
.hero h1{color:#fff;font-size:2.3rem;margin:.2rem 0}.hero p{color:#d8eef1;max-width:900px}
.note{padding:14px 17px;border:1px solid #efce91;border-left:4px solid #d28a20;background:#fff8e9;border-radius:10px;color:#59431f;line-height:1.55}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><div>BREAST HISTOPATHOLOGY · RESEARCH WORKFLOW</div><h1>Image review research lab</h1><p>Patient-grouped transfer learning, patient-level evaluation, calibration, uncertainty flags, and Grad-CAM visual overlays.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="note"><b>Research use only.</b> This prototype is not a medical device, diagnostic system, or substitute for a pathologist. Do not use for patient care. Run locally with public or properly de-identified research images. The model suggestion and heatmap require expert review; explanations are not evidence of biological reasoning.</div>', unsafe_allow_html=True)

train_tab, predict_tab, protocol_tab = st.tabs(["Train / Evaluate", "Predict on new images", "Protocol & limits"])


def _patient_embeddings(manifest, embeddings):
    frame = manifest[["patient_id", "label_index"]].copy()
    columns = [f"e{i}" for i in range(embeddings.shape[1])]
    emb = pd.DataFrame(embeddings, columns=columns)
    return pd.concat([frame.reset_index(drop=True), emb], axis=1).groupby("patient_id", as_index=False).mean(numeric_only=True)


def _reference_distance(patient_embeddings, centroids):
    values = patient_embeddings[[c for c in patient_embeddings.columns if c.startswith("e")]].to_numpy()
    centers = np.stack(centroids)
    return np.linalg.norm(values[:, None, :] - centers[None, :, :], axis=2).min(axis=1)


def _save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")

with train_tab:
    st.subheader("1 · Load a labeled image collection")
    st.caption("Upload one ZIP containing image files, plus a CSV manifest with image_path, patient_id, and label columns. Image paths in the manifest are relative to the ZIP root.")
    col1, col2 = st.columns(2)
    archive = col1.file_uploader("Image archive (.zip)", type=["zip"], key="histo_train_zip")
    manifest = col2.file_uploader("Training manifest (.csv)", type=["csv"], key="histo_train_manifest")
    image_size = st.select_slider("Image resize", options=[96, 128, 160, 224], value=128,
                                  help="Images are resized before transfer learning; very large uploads use significant memory.")
    if st.button("Load and validate dataset", type="primary", disabled=not (archive and manifest)):
        try:
            with st.spinner("Reading images and checking patient labels…"):
                dataset = load_manifest_zip(archive.getvalue(), manifest.getvalue(), image_size=image_size)
                splits = patient_grouped_split(dataset, seed=42)
            st.session_state.histo_dataset = dataset
            st.session_state.histo_splits = splits
            st.session_state.histo_image_size = image_size
            st.success(f"Loaded {len(dataset.manifest):,} images from {dataset.manifest.patient_id.nunique():,} patients; {len(dataset.class_names)} classes.")
        except Exception as exc:
            st.error(f"Dataset could not be prepared: {exc}")
    dataset = st.session_state.get("histo_dataset")
    splits = st.session_state.get("histo_splits")
    if dataset is not None:
        m = dataset.manifest
        a, b, c = st.columns(3)
        a.metric("Images", f"{len(m):,}")
        b.metric("Distinct patients", f"{m.patient_id.nunique():,}")
        c.metric("Classes", ", ".join(dataset.class_names))
        counts = m.groupby("label").agg(images=("image_path", "size"), patients=("patient_id", "nunique"))
        st.dataframe(counts, width="stretch")
        partition_rows = []
        for split_name, indices in splits.items():
            part = m.iloc[indices]
            partition_rows.append({"Partition": split_name.title(), "Images": len(part),
                                   "Patients": part.patient_id.nunique(),
                                   "Patients by class": part.groupby("label").patient_id.nunique().to_dict()})
        st.dataframe(pd.DataFrame(partition_rows), width="stretch", hide_index=True)
        st.caption("All partitions are grouped by patient. A patient cannot contribute images to more than one partition.")
        with st.expander("Manifest preview"):
            st.dataframe(m[["image_path", "patient_id", "label"]].head(20), width="stretch", hide_index=True)
        st.divider()
        st.subheader("2 · Configure and train EfficientNetB0")
        ca, cb, cc, cd = st.columns(4)
        epochs = ca.slider("Maximum epochs", 1, 60, 15)
        batch_size = cb.select_slider("Batch size", options=[4, 8, 16, 32], value=8)
        learning_rate = cc.select_slider("Learning rate", options=[1e-5, 3e-5, 1e-4, 3e-4], value=1e-4, format_func=lambda x: f"{x:g}")
        confidence_threshold = cd.slider("Minimum confidence for suggestion", 0.5, 0.95, 0.65, .05)
        fine_tune = st.checkbox("Fine-tune pretrained backbone", value=False, help="More compute and overfitting risk; frozen ImageNet backbone is a sensible starting point for small datasets.")
        go = st.button("Train and evaluate", type="primary", key="train_histology")
        if go:
            try:
                prog = st.progress(0.0, text="Starting transfer learning…")
                with st.spinner("Training on patient-grouped training data; validation is used for early stopping and calibration."):
                    def epoch_progress(epoch, total, logs):
                        prog.progress(min(epoch / total, .99), text=f"Epoch {epoch}/{total} · train loss {logs.get('loss', 0):.3f} · validation loss {logs.get('val_loss', 0):.3f}")
                    model, embedder, history, seconds = train_image_model(
                        dataset.images, m.label_index.to_numpy(), splits, len(dataset.class_names),
                        image_size=st.session_state.histo_image_size, epochs=epochs, batch_size=batch_size,
                        fine_tune=fine_tune, learning_rate=learning_rate, on_epoch=epoch_progress)
                    prog.progress(1.0, text="Training finished. Evaluating held-out patients…")
                val_idx, test_idx, train_idx = splits["validation"], splits["test"], splits["train"]
                val_probs = predict_images(model, dataset.images[val_idx], batch_size)
                val_manifest = m.iloc[val_idx].reset_index(drop=True)
                val_patient = aggregate_patient_probabilities(val_manifest, val_probs, dataset.class_names)
                val_matrix = np.stack(val_patient.probabilities.to_list())
                temperature = fit_temperature(val_matrix, val_patient.label_index.to_numpy())
                test_probs = predict_images(model, dataset.images[test_idx], batch_size)
                test_manifest = m.iloc[test_idx].reset_index(drop=True)
                test_patient = aggregate_patient_probabilities(test_manifest, test_probs, dataset.class_names)
                test_matrix = apply_temperature(np.stack(test_patient.probabilities.to_list()), temperature)
                train_emb = image_embeddings(embedder, dataset.images[train_idx], batch_size)
                train_pat = _patient_embeddings(m.iloc[train_idx].reset_index(drop=True), train_emb)
                train_cols = [x for x in train_pat.columns if x.startswith("e")]
                centers = [train_pat.loc[train_pat.label_index == i, train_cols].to_numpy().mean(axis=0).tolist() for i in range(len(dataset.class_names))]
                train_dist = _reference_distance(train_pat, centers)
                distance_limit = float(np.quantile(train_dist, .99)) if len(train_dist) else float("inf")
                test_emb = image_embeddings(embedder, dataset.images[test_idx], batch_size)
                test_pat_emb = _patient_embeddings(test_manifest, test_emb)
                distances = _reference_distance(test_pat_emb, centers)
                metrics, report, cm, prediction_table = evaluate_patient_predictions(
                    test_patient, test_matrix, dataset.class_names, seconds, confidence_threshold,
                    distance_limit, distances)
                run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
                model_path = MODEL_DIR / f"{run_id}.keras"
                model.save(model_path)
                metadata = {"run_id": run_id, "architecture": "EfficientNetB0 transfer learning", "class_names": dataset.class_names,
                            "image_size": int(st.session_state.histo_image_size), "temperature": temperature,
                            "confidence_threshold": confidence_threshold, "distance_threshold": distance_limit,
                            "class_centroids": centers, "training_seconds": seconds,
                            "created_utc": datetime.now(timezone.utc).isoformat(),
                            "model_file": model_path.name, "protocol": "Patient-grouped train/validation/test; validation-only temperature calibration; patient-level mean probability aggregation"}
                _save_json(MODEL_DIR / f"{run_id}.json", metadata)
                metric_payload = {"metrics": metrics, "classification_report": report,
                                  "training_history": history, "protocol": metadata["protocol"],
                                  "note": "Exploratory research results. Bootstrap intervals resample held-out patients; small cohort intervals are unstable."}
                _save_json(METRIC_DIR / f"{run_id}.json", metric_payload)
                st.session_state.histo_result = {"run_id": run_id, "model": model, "embedder": embedder,
                    "metadata": metadata, "metrics": metrics, "report": report, "cm": cm,
                    "predictions": prediction_table, "history": history, "test_images": dataset.images[test_idx],
                    "test_manifest": test_manifest, "test_probs": test_matrix}
                st.success(f"Run {run_id} complete · training time {seconds:.1f}s. Model and aggregate metrics saved under results/histopathology/.")
            except Exception as exc:
                st.error(f"Training or evaluation failed: {exc}")
        result = st.session_state.get("histo_result")
        if result:
            st.divider()
            st.subheader("3 · Held-out patient evaluation")
            metric_data = result["metrics"]
            metric_keys = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_specificity", "macro_f1", "roc_auc", "expected_calibration_error"]
            cols = st.columns(4)
            for i, key in enumerate(metric_keys):
                item = metric_data.get(key, {})
                value = item.get("value")
                interval = item.get("ci95", [None, None])
                shown = "—" if value is None else f"{value:.3f}"
                help_text = "" if interval[0] is None else f"Patient bootstrap 95% CI: {interval[0]:.3f} to {interval[1]:.3f}"
                cols[i % 4].metric(key.replace("_", " ").title(), shown, help=help_text)
            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots(figsize=(6, 4))
                ConfusionMatrixDisplay(result["cm"], display_labels=dataset.class_names).plot(ax=ax, cmap="Blues", colorbar=False)
                ax.set_title("Confusion matrix · patients")
                st.pyplot(fig); plt.close(fig)
            with c2:
                history = result["history"]
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(history.get("accuracy", []), label="train")
                ax.plot(history.get("val_accuracy", []), label="validation")
                ax.set(xlabel="Epoch", ylabel="Accuracy", title="Training history"); ax.legend(); ax.grid(alpha=.2)
                st.pyplot(fig); plt.close(fig)
            st.dataframe(result["report"] and pd.DataFrame(result["report"]).T, width="stretch")
            st.download_button("Download held-out patient results CSV", result["predictions"].to_csv(index=False),
                               file_name=f"{result['run_id']}_patient_results.csv", mime="text/csv")
            st.caption("Patient-level percentile bootstrap intervals; with few independent patients, uncertainty remains high. Calibration and confidence are exploratory and need external validation.")
            with st.expander("Pathologist review aid · Grad-CAM example"):
                choices = list(range(len(result["test_images"])))
                sel = st.selectbox("Held-out image", choices, format_func=lambda i: result["test_manifest"].iloc[i].image_path)
                if st.button("Generate Grad-CAM overlay"):
                    try:
                        heat = gradcam_heatmap(result["model"], result["test_images"][sel])
                        fig, ax = plt.subplots(figsize=(6, 5))
                        ax.imshow(result["test_images"][sel].astype(np.uint8)); ax.imshow(heat, cmap="jet", alpha=.38)
                        ax.axis("off"); ax.set_title("Grad-CAM · review cue only")
                        st.pyplot(fig); plt.close(fig)
                    except Exception as exc:
                        st.error(f"Grad-CAM generation failed: {exc}")

with predict_tab:
    st.subheader("Predict on new images")
    model_files = sorted(MODEL_DIR.glob("*.json"), reverse=True)
    if not model_files:
        st.info("Train and save a model first in the Train / Evaluate tab.")
    else:
        meta_path = st.selectbox("Research model", model_files, format_func=lambda x: x.stem)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        st.caption(f"Classes: {', '.join(metadata['class_names'])} · input size {metadata['image_size']} px · saved locally")
        zf, mf = st.columns(2)
        pred_zip = zf.file_uploader("New images ZIP", type=["zip"], key="histo_pred_zip")
        pred_csv = mf.file_uploader("Prediction manifest CSV (image_path, optional patient_id, optional label)", type=["csv"], key="histo_pred_csv")
        independent_source = st.checkbox("I confirm this is a separate source/cohort with no patient overlap", key="histo_independent_source")
        if st.button("Generate review suggestions", type="primary", disabled=not (pred_zip and pred_csv)):
            try:
                import tensorflow as tf
                frame, images = load_prediction_zip(pred_zip.getvalue(), pred_csv.getvalue(), metadata["image_size"])
                loaded = tf.keras.models.load_model(MODEL_DIR / metadata.get("model_file", f"{metadata['run_id']}.keras"))
                raw_probs = predict_images(loaded, images)
                class_names = metadata["class_names"]
                if "label" in frame.columns and frame["label"].notna().any():
                    if frame["label"].isna().any():
                        raise ValueError("The optional external-validation label column must be filled for every image, or omitted entirely.")
                    frame["label"] = frame["label"].astype(str).str.strip()
                    if not set(frame["label"]).issubset(set(class_names)):
                        raise ValueError(f"External labels must match the model classes: {', '.join(class_names)}")
                    if frame.groupby("patient_id")["label"].nunique().gt(1).any():
                        raise ValueError("External validation needs one consistent label per patient.")
                    patients = frame.groupby("patient_id", as_index=False).agg(label=("label", "first"))
                else:
                    patients = frame[["patient_id"]].drop_duplicates().reset_index(drop=True)
                training_dataset = st.session_state.get("histo_dataset")
                if training_dataset is not None:
                    overlap = set(frame.patient_id.astype(str)) & set(training_dataset.manifest.patient_id.astype(str))
                    if overlap:
                        raise ValueError("Prediction patients overlap the current training cohort. Use truly held-out patients and a distinct source/patient namespace.")
                patient_probs = pd.DataFrame(raw_probs, columns=[f"p_{i}" for i in range(len(class_names))])
                tile_scores = pd.concat([frame[["patient_id"]].reset_index(drop=True), patient_probs], axis=1)
                combined = tile_scores.groupby("patient_id", as_index=False).mean(numeric_only=True)
                if "label" in patients:
                    combined = combined.merge(patients, on="patient_id", how="left", validate="one_to_one")
                raw_patient_matrix = combined[[f"p_{i}" for i in range(len(metadata["class_names"]))]].to_numpy()
                matrix = apply_temperature(raw_patient_matrix, metadata["temperature"])
                pred = matrix.argmax(axis=1); conf = matrix.max(axis=1)
                status = np.where(conf < metadata["confidence_threshold"], "Unable to assess — needs review", "Model suggestion")
                # Feature-distance screen is deliberately labeled as a training-reference flag, not a validated OOD detector.
                # Reuse the saved model graph for the training-reference distance flag.
                try:
                    feature_layer = loaded.get_layer("image_embedding")
                    feature_model = tf.keras.Model(loaded.inputs, feature_layer.output)
                    emb = image_embeddings(feature_model, images)
                    grouped = pd.DataFrame(emb)
                    grouped["patient_id"] = frame.patient_id.to_numpy()
                    grouped = grouped.groupby("patient_id", as_index=False).mean(numeric_only=True)
                    centers = np.asarray(metadata["class_centroids"])
                    dist = np.linalg.norm(grouped.drop(columns="patient_id").to_numpy()[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
                    status = np.where(dist > metadata["distance_threshold"], "Outside training reference — needs review", status)
                except Exception:
                    pass
                out = pd.DataFrame({"patient_id": combined.patient_id,
                                    "predicted_label": [metadata["class_names"][i] for i in pred],
                                    "confidence": conf, "review_status": status})
                for i, name in enumerate(class_names): out[f"probability_{name}"] = matrix[:, i]
                if "label" in combined.columns:
                    out["reference_label"] = combined.label.to_numpy()
                st.dataframe(out, width="stretch", hide_index=True)
                st.download_button("Download predictions CSV", out.to_csv(index=False), file_name="histopathology_review_suggestions.csv", mime="text/csv")
                if "label" in combined.columns:
                    if independent_source:
                        external_patients = pd.DataFrame({"patient_id": combined.patient_id,
                            "label_index": combined.label.map({name: i for i, name in enumerate(class_names)}).to_numpy()})
                        ext_metrics, ext_report, ext_cm, _ = evaluate_patient_predictions(
                            external_patients, matrix, class_names, 0.0, metadata["confidence_threshold"])
                        st.markdown("### External-cohort evaluation · patient level")
                        st.caption("Reported only because you confirmed a separate source and no patient overlap. Verify this assumption and cohort provenance independently.")
                        cards = st.columns(4)
                        for i, key in enumerate(["accuracy", "macro_recall", "macro_specificity", "macro_f1", "roc_auc", "expected_calibration_error"]):
                            val = ext_metrics.get(key, {}).get("value")
                            cards[i % 4].metric(key.replace("_", " ").title(), "—" if val is None else f"{val:.3f}")
                        fig, ax = plt.subplots(figsize=(5, 4))
                        ConfusionMatrixDisplay(ext_cm, display_labels=class_names).plot(ax=ax, cmap="Purples", colorbar=False)
                        ax.set_title("External validation · patients"); st.pyplot(fig); plt.close(fig)
                        st.dataframe(pd.DataFrame(ext_report).T, width="stretch")
                    else:
                        st.info("Labels were provided, but external-cohort metrics are hidden until you confirm separate source and no patient overlap.")
                st.warning("A model suggestion is not a diagnosis. Confirm every result with a qualified pathologist and a validated clinical workflow.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

with protocol_tab:
    st.subheader("Data contract and evaluation safeguards")
    st.markdown("""
- Training input is a ZIP of de-identified image tiles and a CSV with `image_path`, `patient_id`, `label`.
- Patient IDs drive the split. Tiles from a patient are always kept in a single partition.
- EfficientNetB0 starts from ImageNet weights. The validation partition controls early stopping and temperature calibration; the test partition is evaluated once after training.
- Tile probabilities are averaged per patient before the reported metrics. Confidence intervals resample patients, not tiles.
- Low confidence and distance from the training embedding centroids trigger an assessment flag. These are exploratory review cues, **not validated uncertainty or out-of-distribution detectors**.
- Grad-CAM only visualizes image regions associated with the model score; it cannot establish what the model learned.
- Upload a separate institution/source for external validation. Randomly splitting images from one cohort is not external validation.
- Whole-slide images should be tiled in a separately quality-controlled preprocessing pipeline. This prototype accepts image tiles, not scanner-native WSI files.

**Not for clinical use.** This is a local research prototype and has not undergone clinical, regulatory, or prospective evaluation. It does not provide medical advice or a diagnosis.
""")
    st.markdown("Dataset example: [BreaKHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-BreakHis/). Verify dataset terms and any required patient metadata mapping before use.")
    st.code("streamlit run histopathology_app.py", language="powershell")
