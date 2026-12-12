"""Streamlit application for interactive tabular deep-learning experiments."""
from __future__ import annotations

import json
import csv
import io
import html
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from deep_learning.data_preprocessing import inspect_frame, prepare_data, select_model_frame
from deep_learning.evaluation import (confusion_figure, evaluate_predictions, roc_pr_figure,
                                      summary_figure, training_figure)
from deep_learning.prediction import (load_preprocessor, predict_frame, save_metadata,
                                      save_json, save_preprocessor)
from deep_learning.training import train_experiment
from wdbc.data import load_wdbc


ROOT = Path(__file__).resolve().parent
DL_ROOT = ROOT / "results" / "deep_learning"
for folder in ("models", "figures", "metrics", "predictions"):
    (DL_ROOT / folder).mkdir(parents=True, exist_ok=True)
CONFIG_PATH = DL_ROOT / "metrics" / "ui_config.json"
DEFAULT_DL_CONFIG = {"architecture": "DNN", "hidden_layers": 2, "neurons": 64,
                     "activation": "relu", "dropout": .25, "batch_normalization": True,
                     "optimizer": "Adam", "learning_rate": .001, "batch_size": 32,
                     "epochs": 100, "early_stopping": True, "patience": 10,
                     "test_size": .2, "seed": 42}


def _load_dl_config():
    """Load the last saved model settings, falling back safely on first run."""
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        merged = {**DEFAULT_DL_CONFIG, **config}
        if merged["architecture"] not in {"DNN", "1D-CNN"}:
            return DEFAULT_DL_CONFIG.copy()
        return merged
    except (OSError, ValueError, TypeError):
        return DEFAULT_DL_CONFIG.copy()

st.set_page_config(page_title="WDBC Deep Learning Lab", page_icon="🧬", layout="wide")
st.markdown("""
<style>
:root { --ink:#12253b; --muted:#64748b; --line:#e4eaf1; --blue:#2563eb; --teal:#0f8b8d; }
.stApp {background:#f4f7fb;color:var(--ink);}
[data-testid="stHeader"] {background:rgba(244,247,251,.84);}
[data-testid="stMainBlockContainer"] {max-width:1480px;padding-top:1.5rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#12253b 0%,#172f49 100%);border-right:1px solid #203b56;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label {color:#e6eef8;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#9fb2c9;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:.35rem .45rem;border-radius:8px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:rgba(255,255,255,.08);}
[data-testid="stMetric"] {background:#fff;border:1px solid var(--line);padding:16px 18px;border-radius:14px;box-shadow:0 2px 9px rgba(15,35,60,.035);}
[data-testid="stMetricLabel"] p {color:#718096;font-size:.82rem;font-weight:600;letter-spacing:.02em;}
[data-testid="stMetricValue"] {color:var(--ink);font-weight:750;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:var(--line)!important;border-radius:16px!important;}
.page-heading {display:flex;flex-direction:column;gap:.35rem;margin:.15rem 0 1.35rem;padding:.25rem 0 .95rem;border-bottom:1px solid var(--line);}
.eyebrow {font-size:.72rem;letter-spacing:.15em;text-transform:uppercase;font-weight:800;color:#34728f;}
.heading-row {display:flex;align-items:center;justify-content:space-between;gap:1rem;}
.heading-row h1 {font-size:2rem;margin:0;color:var(--ink);letter-spacing:-.035em;}
.page-subtitle {margin:0;color:var(--muted);font-size:.98rem;max-width:850px;}
.hero {padding:2rem 2.1rem;border-radius:22px;background:radial-gradient(circle at 87% 12%,rgba(80,196,204,.32),transparent 28%),linear-gradient(118deg,#10253c 0%,#164e68 58%,#087e83 100%);color:white;margin:.3rem 0 1.25rem;box-shadow:0 16px 36px rgba(20,62,83,.18);}
.hero h1 {font-size:2.45rem;letter-spacing:-.04em;color:white;margin:.25rem 0 .45rem;}
.hero p {color:#d4eaf0;font-size:1rem;max-width:760px;margin:0;line-height:1.65;}
.hero-kicker {color:#9edfe2;font-size:.75rem;font-weight:800;text-transform:uppercase;letter-spacing:.16em;}
.note {padding:14px 17px;border:1px solid #d8e8ef;border-left:4px solid #2789a0;background:#eef7f9;border-radius:10px;color:#25495e;line-height:1.55;}
.soft-card {background:#fff;border:1px solid var(--line);padding:18px 20px;border-radius:15px;box-shadow:0 2px 9px rgba(15,35,60,.035);height:100%;}
.soft-card h3 {font-size:1rem;margin:0 0 .4rem;color:var(--ink);}
.soft-card p {margin:0;color:var(--muted);font-size:.9rem;line-height:1.55;}
.step-number {color:#0c8c91;font-weight:800;font-size:.76rem;letter-spacing:.12em;text-transform:uppercase;}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"] button {border-radius:10px;font-weight:700;min-height:2.65rem;}
.stButton>button[kind="primary"],[data-testid="stFormSubmitButton"] button[kind="primary"] {background:linear-gradient(100deg,#176bb3,#087e83);border:0;}
[data-testid="stFileUploader"] {background:#fff;border:1px dashed #a9bdcf;border-radius:14px;padding:.35rem;}
.stTabs [data-baseweb="tab-list"] {gap:.5rem;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"] {border-radius:9px 9px 0 0;padding:.65rem 1rem;font-weight:650;}
[data-testid="stProgress"] > div > div {background:linear-gradient(90deg,#2563eb,#0f9b8e);}
div[data-testid="stAlert"] {border-radius:12px;}
@media(max-width:800px){.heading-row h1{font-size:1.55rem}.hero{padding:1.35rem}.hero h1{font-size:1.8rem}}
</style>
""", unsafe_allow_html=True)


PAGE_OPTIONS = {
    "🏠  Project overview": "Home / Project Overview",
    "📂  Dataset workspace": "Upload Dataset",
    "🔎  Explore data": "Data Exploration",
    "🧠  Model configuration": "Deep Learning Configuration",
    "⚡  Train a model": "Model Training",
    "📈  Evaluation": "Model Evaluation",
    "🎯  Make predictions": "Predict on New Data",
    "⚖️  ML vs deep learning": "Traditional ML vs Deep Learning",
}


PAGE_DESCRIPTIONS = {
    "Upload Dataset": ("DATA WORKSPACE", "Bring a CSV into the analysis workspace and choose its target and input features."),
    "Data Exploration": ("UNDERSTAND YOUR DATA", "Inspect feature types, missing values, class balance, and duplicates before training."),
    "Deep Learning Configuration": ("MODEL DESIGN", "Tune a dense neural network or compare it with an experimental 1D convolutional model."),
    "Model Training": ("EXPERIMENT RUNNER", "Train with a validation split, early stopping, and leakage-safe preprocessing."),
    "Model Evaluation": ("HELD-OUT RESULTS", "Review measured test metrics, classification detail, and diagnostic plots."),
    "Predict on New Data": ("INFERENCE WORKSPACE", "Reuse a saved model for a batch CSV or one manually entered observation."),
    "Traditional ML vs Deep Learning": ("RESEARCH COMPARISON", "Explore results side by side with each evaluation protocol clearly identified."),
}


def render_page_header(page: str):
    eyebrow, subtitle = PAGE_DESCRIPTIONS[page]
    title = html.escape(page)
    st.markdown(f"<div class='page-heading'><div class='eyebrow'>{html.escape(eyebrow)}</div>"
                f"<div class='heading-row'><h1>{title}</h1></div>"
                f"<p class='page-subtitle'>{html.escape(subtitle)}</p></div>", unsafe_allow_html=True)


MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def _read_upload(file) -> pd.DataFrame:
    size = getattr(file, "size", None)
    if size is not None and size > MAX_UPLOAD_BYTES:
        raise ValueError("CSV is larger than the 100 MB upload limit. Reduce the file size and try again.")
    try:
        raw = file.getvalue() if hasattr(file, "getvalue") else None
        if raw:
            header = next(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
            stripped = [str(name).strip() for name in header]
            if any(not name for name in stripped):
                raise ValueError("The CSV contains an empty column name. Add a name to every header column.")
            if len(set(stripped)) != len(stripped):
                raise ValueError("The CSV has duplicate column names after trimming spaces. Rename the duplicates.")
            file.seek(0)
        frame = pd.read_csv(file)
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("The CSV"):
            raise
        raise ValueError(f"Could not read this file as a CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("The uploaded CSV contains no rows.")
    if frame.columns.duplicated().any():
        raise ValueError("The CSV has duplicate column names. Rename them before uploading.")
    frame.columns = [str(column).strip() for column in frame.columns]
    if any(not column for column in frame.columns):
        raise ValueError("The CSV contains an empty column name. Add a name to every header column.")
    return frame


def _get_frame(source: str, upload):
    if source == "Built-in WDBC dataset":
        ds = load_wdbc()
        data = pd.DataFrame(ds.X, columns=ds.feature_names)
        data["diagnosis"] = np.where(ds.y == 1, "malignant", "benign")
        return data, "WDBC built-in", True
    if upload is None:
        return None, None, False
    return _read_upload(upload), upload.name, False


def _save_training_artifacts(experiment_id: str, result: dict, metrics: dict,
                             target: str, source_name: str, architecture: str, config: dict,
                             frame_info: dict, feature_types: dict[str, str], is_builtin_wdbc: bool):
    models = DL_ROOT / "models"
    metric_dir = DL_ROOT / "metrics"
    figures = DL_ROOT / "figures"
    predictions = DL_ROOT / "predictions"
    model_path = models / f"{experiment_id}.keras"
    preprocessor_path = models / f"{experiment_id}.preprocessor.joblib"
    metrics_path = metric_dir / f"{experiment_id}.json"
    metadata_path = models / f"{experiment_id}.metadata.json"
    written = [model_path]
    try:
        save_preprocessor(result["preprocessor"], str(preprocessor_path))
        written.append(preprocessor_path)
        metadata = {"schema_version": 1, "experiment_id": experiment_id,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "architecture": architecture, "source": source_name, "target": target,
                    "feature_columns": result["feature_columns"], "class_names": result["class_names"],
                    "feature_types": feature_types, "feature_defaults": result["feature_defaults"],
                    "task": result["task"], "config": config, "model_path": str(model_path),
                    "preprocessor_path": str(preprocessor_path), "metrics_path": str(metrics_path),
                    "is_builtin_wdbc": is_builtin_wdbc}
        stored_metrics = {k: v for k, v in metrics.items() if k != "classification_report"}
        stored_metrics.update({"schema_version": 1, "classification_report": metrics["classification_report"],
                               "experiment_id": experiment_id, "architecture": architecture,
                               "source": source_name, "target": target,
                               "feature_columns": result["feature_columns"], "class_names": result["class_names"],
                               "feature_types": feature_types, "task": result["task"], "split": frame_info,
                               "selected_epochs": result["selected_epochs"], "config": config,
                               "training_history": result["history"],
                               "test_labels": np.asarray(result["test_labels"]).tolist(),
                               "probabilities": np.asarray(result["probabilities"]).tolist(),
                               "model_path": str(model_path), "preprocessor_path": str(preprocessor_path),
                               "is_builtin_wdbc": is_builtin_wdbc})

        pred = pd.DataFrame({"actual": [result["class_names"][int(i)] for i in result["test_labels"]],
                             "predicted": [result["class_names"][int(i)] for i in metrics["prediction"]]})
        probs = np.asarray(result["probabilities"])
        if len(result["class_names"]) == 2:
            probs = np.column_stack([1 - probs, probs])
        pred["confidence"] = probs.max(axis=1)
        for i, label in enumerate(result["class_names"]):
            pred[f"probability_{label}"] = probs[:, i]
        pred_path = predictions / f"{experiment_id}_test_predictions.csv"
        pred_tmp = predictions / f"{experiment_id}_test_predictions.tmp.csv"
        pred.to_csv(pred_tmp, index=False)
        os.replace(pred_tmp, pred_path)
        written.append(pred_path)

        chart_paths = {}
        chart_makers = {"training": training_figure(result["history"]),
                        "confusion": confusion_figure(metrics, result["class_names"]),
                        "roc_pr": roc_pr_figure(result["test_labels"], result["probabilities"], result["class_names"]),
                        "summary": summary_figure(metrics)}
        import matplotlib.pyplot as plt
        for name, fig in chart_makers.items():
            path = figures / f"{experiment_id}_{name}.png"
            temporary = figures / f"{experiment_id}_{name}.tmp.png"
            try:
                fig.savefig(temporary, dpi=150, bbox_inches="tight")
                os.replace(temporary, path)
            finally:
                plt.close(fig)
                if temporary.exists():
                    temporary.unlink()
            written.append(path)
            chart_paths[name] = str(path)

        stored_metrics["test_predictions_path"] = str(pred_path)
        stored_metrics["figures"] = chart_paths
        save_json(stored_metrics, str(metrics_path))
        written.append(metrics_path)
        metadata.update({"test_predictions_path": str(pred_path), "figures": chart_paths})
        save_metadata(metadata, str(metadata_path))
    except Exception:
        for path in written:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        metadata_path.unlink(missing_ok=True)
        raise
    return metadata | {"metrics_path": str(metrics_path), "test_predictions_path": str(pred_path),
                       "figures": chart_paths}


def _saved_experiments():
    items = []
    for path in sorted((DL_ROOT / "models").glob("*.metadata.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            items.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return items


def _prediction_output(metadata, model, preprocessor, frame):
    expected = metadata["feature_columns"]
    return predict_frame(model, preprocessor, frame, expected, metadata["class_names"],
                         metadata["architecture"], metadata.get("feature_types"))


def _comparison_table(metadata):
    if not metadata.get("is_builtin_wdbc"):
        st.info("Traditional benchmark comparison is available for experiments trained on the built-in WDBC dataset.")
        return
    metric = json.loads(Path(metadata["metrics_path"]).read_text(encoding="utf-8"))
    rows = [{"Model": f"Deep Learning ({metadata['architecture']})", "Accuracy": metric["accuracy"],
             "ROC-AUC": metric["roc_auc"], "Precision": metric["precision"], "Recall": metric["recall"],
             "F1": metric["f1"], "Training time (s)": metric["training_seconds"],
             "Evaluation protocol": "Stratified holdout; user-selected test fraction"}]
    baseline_path = ROOT / "results" / "wdbc" / "nested.json"
    oof_path = ROOT / "results" / "wdbc" / "oof.npz"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["results"]
        precision_by_model = {}
        try:
            from sklearn.metrics import precision_score
            oof = np.load(oof_path, allow_pickle=False)
            ds = load_wdbc()
            for name in baseline:
                scores = np.asarray(oof[name])
                precision_by_model[name] = float(precision_score(np.tile(ds.y, scores.shape[0]),
                                                                  (scores.reshape(-1) >= .5).astype(int),
                                                                  zero_division=0))
        except (OSError, KeyError, ValueError):
            precision_by_model = {}
        for name, values in baseline.items():
            average = lambda key: float(np.mean(values.get(key, []))) if values.get(key) else None
            rows.append({"Model": name, "Accuracy": average("acc"), "ROC-AUC": average("auc"),
                         "Precision": precision_by_model.get(name), "Recall": average("sens"),
                         "F1": average("f1"), "Training time (s)": average("time"),
                         "Evaluation protocol": "Nested 5-fold CV, 3 repeats (saved benchmark)"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.markdown('<div class="note">These results use different evaluation protocols and may use different splits. This table is descriptive; it does not establish that one model is better. Traditional precision is derived from saved out-of-fold probabilities at threshold 0.5.</div>', unsafe_allow_html=True)


st.sidebar.markdown("# 🧬 DataLab")
st.sidebar.caption("WDBC · TABULAR DEEP LEARNING")
page_choice = st.sidebar.radio("Workspace", list(PAGE_OPTIONS), label_visibility="collapsed", key="workspace_nav")
page = PAGE_OPTIONS[page_choice]
st.sidebar.divider()
st.sidebar.markdown("### Dataset")
source = st.sidebar.radio("Dataset", ["Built-in WDBC dataset", "Upload a CSV"])
uploaded = st.sidebar.file_uploader("Choose a dataset CSV", type=["csv"], key="dataset_csv",
                                    help="CSV only · up to 100 MB")
st.sidebar.caption(f"{len(_saved_experiments())} saved experiment(s)")

try:
    frame, source_name, is_builtin = _get_frame(source, uploaded)
except ValueError as exc:
    st.sidebar.error(str(exc))
    frame, source_name, is_builtin = None, None, False

if source == "Upload a CSV" and frame is None:
    st.sidebar.info("Upload a CSV file to continue.")
if frame is not None:
    try:
        inspect_frame(frame)
        prior_key = st.session_state.get("frame_key")
        current_key = f"{source}:{source_name}:{len(frame)}:{','.join(map(str, frame.columns))}"
        if prior_key != current_key:
            st.session_state.frame_key = current_key
            st.session_state.pop("target_col", None)
            st.session_state.pop("feature_cols", None)
        target_index = (frame.columns.get_loc("diagnosis") if is_builtin and "diagnosis" in frame.columns
                        else len(frame.columns) - 1)
        target = st.sidebar.selectbox("Target column", list(frame.columns), index=target_index, key="target_col")
        feature_options = [c for c in frame.columns if c != target]
        features = st.sidebar.multiselect("Input features", feature_options, default=feature_options,
                                          key="feature_cols")
        st.sidebar.caption(f"{len(frame):,} rows · {len(frame.columns)} columns")
        st.sidebar.markdown("---")
        st.sidebar.caption(f"{source_name} is ready for exploration.")
    except ValueError as exc:
        st.sidebar.error(str(exc))
        frame = None

if page == "Home / Project Overview":
    st.markdown('<div class="hero"><div class="hero-kicker">Research workflow · version 1.0</div><h1>Turn tabular data into a reproducible experiment.</h1><p>Explore a dataset, train a regularised neural network, and inspect measured held-out results—all in one local workspace.</p></div>', unsafe_allow_html=True)
    st.markdown("### Your experiment workspace")
    a, b, c, d = st.columns(4)
    a.metric("Dataset", "WDBC" if is_builtin else ("CSV ready" if frame is not None else "Waiting"))
    b.metric("Architectures", "2", help="Dense neural network and experimental 1D-CNN")
    c.metric("Classification", "Binary + multi")
    d.metric("Saved runs", len(_saved_experiments()))
    st.markdown("### A guided workflow")
    cards = st.columns(4)
    card_content = [
        ("01 · PREPARE", "Explore", "Check data quality, target balance, and input features."),
        ("02 · CONFIGURE", "Design", "Set architecture, regularisation, optimizer, and split."),
        ("03 · TRAIN", "Experiment", "Use a validation split and early stopping; evaluate once on held-out data."),
        ("04 · APPLY", "Predict", "Reload saved runs and predict on CSVs or a single observation."),
    ]
    for col, (step, title, body) in zip(cards, card_content):
        col.markdown(f"<div class='soft-card'><div class='step-number'>{step}</div><h3>{title}</h3><p>{body}</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='note' style='margin-top:1rem'><b>Research note:</b> the 1D-CNN imposes a local order on selected columns. Treat it as an experimental architecture; compare models using the same split before drawing conclusions.</div>", unsafe_allow_html=True)
    st.markdown("### Separate tool · Breast imaging report companion")
    st.markdown("<div class='soft-card'><h3>Read the wording in a mammogram, breast ultrasound, or breast MRI report</h3><p>This separate local tool organizes the radiologist’s written Findings, Impression, BI-RADS wording, and stated follow-up, with a few plain-language term notes. It does not read scan images or provide a new diagnosis or treatment plan. Do not upload identifiable medical reports to this public demo.</p></div>", unsafe_allow_html=True)
    st.code(r".\.venv-dl\Scripts\python.exe -m streamlit run report_companion_app.py --server.address 127.0.0.1", language="powershell")
    if frame is not None:
        st.markdown("### Dataset preview")
        st.dataframe(frame.head(8), width="stretch")

elif page == "Upload Dataset":
    render_page_header(page)
    st.markdown("<div class='soft-card'><h3>Import a tabular dataset</h3><p>Use a header row with one observation per row. Choose the target and eligible features in the sidebar. Your data remains in this local app session.</p></div>", unsafe_allow_html=True)
    if frame is not None:
        st.success(f"Loaded {source_name} · {len(frame):,} rows · {len(frame.columns)} columns")
        st.download_button("Download a copy of this dataset", frame.to_csv(index=False).encode("utf-8"),
                           file_name="dataset_preview.csv", mime="text/csv")
        st.dataframe(frame.head(20), width="stretch")
        st.caption(f"{len(frame):,} rows × {len(frame.columns)} columns")

elif page == "Data Exploration":
    render_page_header(page)
    if frame is None:
        st.info("Select a dataset in the sidebar first.")
    else:
        info = inspect_frame(frame)
        cols = st.columns(4)
        cols[0].metric("Rows", f"{info['rows']:,}")
        cols[1].metric("Columns", info["columns"])
        cols[2].metric("Exact duplicate rows", info["duplicate_rows"])
        cols[3].metric("Missing cells", sum(info["missing"].values()))
        detail_tabs = st.tabs(["Target balance", "Column profile", "Preview"])
        with detail_tabs[0]:
            if "target" in locals() and target:
                distribution = frame[target].astype("string").fillna("Missing target").value_counts(dropna=False)
                st.caption(f"Selected target · {target}")
                st.bar_chart(distribution, color="#12878c")
                st.dataframe(distribution.rename("Rows").to_frame(), width="stretch")
            else:
                st.info("Choose the target column in the sidebar to view class balance.")
        with detail_tabs[1]:
            profile = pd.DataFrame({"Type": frame.dtypes.astype(str), "Missing": frame.isna().sum(),
                                    "Unique values": frame.nunique(dropna=True)})
            st.dataframe(profile, width="stretch")
            numeric = frame[info["numeric"]].describe().T if info["numeric"] else pd.DataFrame()
            if not numeric.empty:
                with st.expander("Numerical feature summary", expanded=False):
                    st.dataframe(numeric, width="stretch")
            if len(info["numeric"]) >= 2:
                with st.expander("Numerical feature correlations", expanded=False):
                    import matplotlib.pyplot as plt
                    matrix = frame[info["numeric"]].corr(numeric_only=True)
                    if len(matrix.columns) > 24:
                        st.caption("Showing the first 24 numerical columns to keep the chart readable.")
                        matrix = matrix.iloc[:24, :24]
                    fig, ax = plt.subplots(figsize=(max(6, len(matrix.columns) * .38),
                                                    max(4, len(matrix.columns) * .32)))
                    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
                    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90, fontsize=7)
                    ax.set_yticks(range(len(matrix.index)), matrix.index, fontsize=7)
                    fig.colorbar(image, ax=ax, fraction=.025, pad=.03, label="Correlation")
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)
        with detail_tabs[2]:
            st.dataframe(frame.head(50), width="stretch")

elif page == "Deep Learning Configuration":
    render_page_header(page)
    if frame is None:
        st.info("Select a dataset in the sidebar first.")
    else:
        saved_config = st.session_state.get("dl_config", _load_dl_config())
        st.markdown("<div class='note'><b>DNN is the default.</b> The 1D-CNN treats selected columns as an ordered sequence; use it as an experiment, not an assumed improvement.</div>", unsafe_allow_html=True)
        with st.container(border=True):
            architecture_options = ["DNN", "1D-CNN"]
            architecture = st.selectbox("Architecture", architecture_options,
                                        index=architecture_options.index(saved_config["architecture"]))
            l, r = st.columns(2)
            hidden_layers = l.slider("Hidden layers", 1, 6, saved_config["hidden_layers"])
            neurons = r.slider("Neurons per hidden layer", 8, 256, saved_config["neurons"], step=8)
            activation_options = ["relu", "tanh", "elu"]
            activation = l.selectbox("Activation", activation_options,
                                     index=activation_options.index(saved_config["activation"]))
            dropout = r.slider("Dropout", 0.0, 0.7, saved_config["dropout"], step=0.05)
            batch_norm = l.checkbox("Batch normalization", value=saved_config["batch_normalization"])
            optimizer_options = ["Adam", "RMSprop", "SGD"]
            optimizer = r.selectbox("Optimizer", optimizer_options,
                                    index=optimizer_options.index(saved_config["optimizer"]))
        with st.container(border=True):
            st.markdown("#### Training controls")
            l, r = st.columns(2)
            learning_rates = [0.0001, 0.0003, 0.001, 0.003, 0.01]
            learning_rate = l.select_slider("Learning rate", options=learning_rates,
                                            value=saved_config["learning_rate"], format_func=lambda x: f"{x:g}")
            batch_size = r.select_slider("Batch size", options=[8, 16, 32, 64, 128], value=saved_config["batch_size"])
            epochs = l.slider("Maximum epochs", 5, 300, saved_config["epochs"], step=5)
            early_stopping = r.checkbox("Early stopping", value=saved_config["early_stopping"])
            patience = r.slider("Early stopping patience", 3, 30, saved_config["patience"]) if early_stopping else saved_config["patience"]
            test_size = st.slider("Test split", 0.1, 0.4, saved_config["test_size"], step=0.05)
            st.caption("The test split remains untouched until final evaluation. Validation data is drawn from the training split.")
        if st.button("Save configuration", type="primary"):
            st.session_state.dl_config = {"architecture": architecture, "hidden_layers": hidden_layers,
                                          "neurons": neurons, "activation": activation, "dropout": dropout,
                                          "batch_normalization": batch_norm, "optimizer": optimizer,
                                          "learning_rate": learning_rate, "batch_size": batch_size,
                                          "epochs": epochs, "early_stopping": early_stopping,
                                          "patience": patience, "test_size": test_size,
                                          "seed": 42}
            try:
                save_json(st.session_state.dl_config, CONFIG_PATH)
                st.success("Configuration saved and will be available on the training page.")
            except OSError as exc:
                st.error(f"Could not save the configuration: {exc}")

elif page == "Model Training":
    render_page_header(page)
    if frame is None:
        st.info("Select or upload a dataset first.")
    elif not features:
        st.warning("Select at least one input feature in the sidebar.")
    else:
        config = st.session_state.get("dl_config", _load_dl_config())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Architecture", config["architecture"])
        m2.metric("Selected features", len(features))
        m3.metric("Test split", f"{config['test_size']:.0%}")
        m4.metric("Max epochs", config["epochs"])
        st.markdown("<div class='note'><b>Leakage-safe pipeline:</b> imputation, scaling, and one-hot encoding are fitted on training rows only. Validation is used for epoch selection; the held-out test split is used for final evaluation.</div>", unsafe_allow_html=True)
        with st.expander("Review training data handling", expanded=False):
            candidate = frame.loc[:, list(features) + [target]]
            st.write({"Duplicate selected rows to remove": int(candidate.duplicated().sum()),
                      "Rows with a missing target": int(frame[target].isna().sum()),
                      "Missing selected input cells": int(frame[list(features)].isna().sum().sum()),
                      "Classes": frame[target].nunique(dropna=True)})
        if st.button("Train model", type="primary", width="stretch"):
            progress = st.progress(0, text="Preparing data…")
            status = st.empty()
            try:
                X, labels, selected_features = select_model_frame(frame, target, features)
                class_counts = labels.value_counts()
                if class_counts.min() < 3:
                    raise ValueError("Each target class needs at least 3 rows to create stratified train, validation, and test splits.")
                prepared = prepare_data(X, labels, config["test_size"])
                experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
                model_path = DL_ROOT / "models" / f"{experiment_id}.keras"
                def on_epoch(epoch, total, logs):
                    progress.progress(min(.9, .9 * epoch / max(total, 1)), text=f"Epoch {epoch}/{total}")
                    status.caption(f"Training loss {logs.get('loss', float('nan')):.4f} · validation loss {logs.get('val_loss', float('nan')):.4f} · training accuracy {logs.get('accuracy', 0):.3f} · validation accuracy {logs.get('val_accuracy', 0):.3f}")
                with st.spinner("Training model and refitting on the complete training split…"):
                    result = train_experiment(prepared, config["architecture"], config, str(model_path), on_epoch)
                metrics = evaluate_predictions(result["test_labels"], result["probabilities"],
                                               result["class_names"], result["training_seconds"])
                frame_info = {"train_validation_rows": len(prepared.X_train_validation_raw),
                              "test_rows": len(prepared.y_test), "test_fraction": config["test_size"],
                              "validation_fraction_within_training": .2, "random_state": config["seed"],
                              "source_rows": len(frame),
                              "duplicate_rows_removed": int(frame.loc[:, list(features) + [target]].duplicated().sum()),
                              "missing_target_rows_removed": int(frame[target].isna().sum()),
                              "rows_used_after_cleaning": len(X)}
                saved = _save_training_artifacts(experiment_id, result, metrics, target, source_name,
                                                 config["architecture"], config, frame_info,
                                                 {c: ("numeric" if pd.api.types.is_numeric_dtype(frame[c]) else "categorical")
                                                  for c in selected_features},
                                                 bool(is_builtin and target == "diagnosis"))
                st.session_state.active_experiment = saved
                st.session_state.active_metrics = metrics
                st.session_state.active_history = result["history"]
                st.session_state.active_roc_payload = {"y": result["test_labels"],
                                                       "probabilities": result["probabilities"]}
                st.session_state.active_model = result["model"]
                st.session_state.active_preprocessor = result["preprocessor"]
                st.session_state.active_model_id = experiment_id
                st.session_state.active_target = target
                progress.progress(1.0, text="Training and evaluation complete")
                status.success(f"Run {experiment_id} saved · {result['selected_epochs']} selected epochs · {result['training_seconds']:.1f} seconds")
                st.success("The held-out test split was evaluated after training; it was not used to fit preprocessing or select epochs.")
                st.markdown("##### Test-set snapshot")
                summary_cols = st.columns(5)
                for col, label, key in zip(summary_cols, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                                           ["accuracy", "precision", "recall", "f1", "roc_auc"]):
                    value = metrics[key]
                    col.metric(label, f"{value:.3f}" if value is not None else "N/A")
                if st.button("Open evaluation dashboard", key="goto_eval_from_train"):
                    st.session_state.workspace_nav = next(k for k, v in PAGE_OPTIONS.items() if v == "Model Evaluation")
                    st.rerun()
            except ImportError as exc:
                st.error(f"A required package is missing: {exc}. Install the project requirements and launch the app again.")
            except Exception as exc:
                st.error(f"Training could not be completed: {exc}")

elif page == "Model Evaluation":
    render_page_header(page)
    metrics = st.session_state.get("active_metrics")
    metadata = st.session_state.get("active_experiment")
    if not metrics or not metadata:
        saved = _saved_experiments()
        if saved:
            selected_id = st.selectbox("Saved experiment", [m["experiment_id"] for m in saved])
            metadata = next(m for m in saved if m["experiment_id"] == selected_id)
            try:
                metrics = json.loads(Path(metadata["metrics_path"]).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not read saved evaluation results: {exc}")
    if not metrics or not metadata:
        st.info("Train a model in Model Training to view its evaluation dashboard.")
    else:
        c = st.columns(6)
        for col, label, key in zip(c, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Training time"],
                                   ["accuracy", "precision", "recall", "f1", "roc_auc", "training_seconds"]):
            value = metrics[key]
            col.metric(label, f"{value:.3f}" if value is not None and key != "training_seconds" else
                       (f"{value:.1f} s" if value is not None else "N/A"))
        st.caption(f"{metadata['architecture']} · {metrics['task']} classification · test set of {metadata['source']} · {metadata['experiment_id']}")
        st.download_button("Download held-out predictions", Path(metadata["test_predictions_path"]).read_bytes(),
                           file_name=Path(metadata["test_predictions_path"]).name, mime="text/csv")
        tab_summary, tab_training, tab_classification, tab_curves = st.tabs(
            ["Performance", "Training diagnostics", "Classification detail", "ROC & precision-recall"])
        with tab_summary:
            left, right = st.columns([1, 1.2])
            left.pyplot(summary_figure(metrics), width="stretch")
            left.markdown("<div class='soft-card'><h3>Evaluation protocol</h3><p>Metrics shown here are measured on the untouched held-out test split for this run.</p></div>", unsafe_allow_html=True)
            right.pyplot(confusion_figure(metrics, metadata["class_names"]), width="stretch")
        with tab_training:
            history = st.session_state.get("active_history") or metrics.get("training_history", {})
            st.pyplot(training_figure(history), width="stretch")
            st.caption("Training and validation curves come from the fit used for epoch selection. The final model is refit on all training rows using the selected epoch count.")
        with tab_classification:
            left, right = st.columns([1.1, 1])
            left.pyplot(confusion_figure(metrics, metadata["class_names"]), width="stretch")
            right.subheader("Classification report")
            right.dataframe(pd.DataFrame(metrics["classification_report"]).T, width="stretch")
        with tab_curves:
            roc_payload = st.session_state.get("active_roc_payload") or {
                "y": metrics.get("test_labels", []), "probabilities": metrics.get("probabilities", [])}
            if roc_payload and len(roc_payload["y"]):
                st.pyplot(roc_pr_figure(roc_payload["y"], roc_payload["probabilities"], metadata["class_names"]), width="stretch")
            else:
                st.info("Curve data is not available for this saved experiment.")

elif page == "Predict on New Data":
    render_page_header(page)
    experiments = _saved_experiments()
    active = st.session_state.get("active_experiment")
    if active and active not in experiments:
        experiments.insert(0, active)
    selected = None
    if experiments:
        options = [f"{x['experiment_id']} · {x['architecture']} · {x['source']}" for x in experiments]
        choice = st.selectbox("Saved model", options)
        selected = experiments[options.index(choice)]
        loaded_id = st.session_state.get("active_model_id")
        if loaded_id != selected["experiment_id"] and st.button("Load selected model", type="primary"):
            try:
                import tensorflow as tf
                if not Path(selected["model_path"]).is_file() or not Path(selected["preprocessor_path"]).is_file():
                    raise FileNotFoundError("The model or preprocessor file is missing from this experiment.")
                st.session_state.active_model = tf.keras.models.load_model(selected["model_path"])
                st.session_state.active_preprocessor = load_preprocessor(selected["preprocessor_path"])
                st.session_state.active_experiment = selected
                st.session_state.active_model_id = selected["experiment_id"]
                st.success(f"Loaded {selected['experiment_id']}")
            except Exception as exc:
                st.error(f"Could not load this saved model: {exc}")
        elif loaded_id == selected["experiment_id"]:
            st.success(f"Active model · {selected['architecture']} · {selected['experiment_id']}")
    else:
        st.info("Train a model first. Saved experiments can be loaded here after a session restart.")
    metadata = st.session_state.get("active_experiment")
    model = st.session_state.get("active_model")
    preprocessor = st.session_state.get("active_preprocessor")
    if (metadata and model is not None and preprocessor is not None and
            st.session_state.get("active_model_id") == metadata.get("experiment_id")):
        st.markdown("<div class='note'>Prediction rows are transformed with the saved preprocessing pipeline. Extra columns are ignored; every selected model feature must be present.</div>", unsafe_allow_html=True)
        template = pd.DataFrame(columns=metadata["feature_columns"])
        st.download_button("Download input CSV template", template.to_csv(index=False).encode("utf-8"),
                           file_name="prediction_input_template.csv", mime="text/csv")
        upload_tab, manual_tab = st.tabs(["Batch CSV", "Single observation"])
        with upload_tab:
            prediction_file = st.file_uploader("Upload prediction data", type=["csv"], key="prediction_csv")
            if prediction_file is not None:
                try:
                    new_data = _read_upload(prediction_file)
                    pred = _prediction_output(metadata, model, preprocessor, new_data)
                    output = pd.concat([new_data.reset_index(drop=True), pred], axis=1)
                    st.metric("Rows predicted", f"{len(output):,}")
                    st.dataframe(output.head(30), width="stretch")
                    st.download_button("Download predictions CSV", output.to_csv(index=False).encode("utf-8"),
                                       file_name="deep_learning_predictions.csv", mime="text/csv")
                except Exception as exc:
                    st.error(f"Prediction could not be generated: {exc}")
        with manual_tab:
            st.caption("Enter one row using the same feature names and units as the training dataset.")
            fields = {}
            raw_numeric = {name for name in metadata["feature_columns"]
                           if metadata.get("feature_types", {}).get(name) == "numeric"}
            with st.form("manual_prediction"):
                columns = st.columns(3)
                for index, name in enumerate(metadata["feature_columns"]):
                    col = columns[index % len(columns)]
                    default = metadata.get("feature_defaults", {}).get(name, 0.0)
                    if name in raw_numeric:
                        fields[name] = col.number_input(str(name), value=float(default), key=f"manual_{name}")
                    else:
                        fields[name] = col.text_input(str(name), value=str(default), key=f"manual_{name}")
                submitted = st.form_submit_button("Predict observation", type="primary")
            if submitted:
                try:
                    pred = _prediction_output(metadata, model, preprocessor, pd.DataFrame([fields]))
                    st.dataframe(pred, width="stretch")
                except Exception as exc:
                    st.error(f"Manual prediction failed: {exc}")
    elif selected:
        st.info("Load the selected experiment to activate its prediction tools.")

elif page == "Traditional ML vs Deep Learning":
    render_page_header(page)
    st.markdown("<div class='note'><b>Read the protocol column.</b> Traditional results use repeated nested cross-validation; deep-learning results use a stratified holdout split. These rows are descriptive context, not a paired comparison.</div>", unsafe_allow_html=True)
    candidates = [m for m in _saved_experiments() if m.get("is_builtin_wdbc")]
    if candidates:
        choice = st.selectbox("WDBC deep-learning experiment", [m["experiment_id"] for m in candidates])
        chosen = next(m for m in candidates if m["experiment_id"] == choice)
        _comparison_table(chosen)
    else:
        st.info("Train a model using the built-in WDBC dataset to compare it descriptively with the saved traditional benchmark.")

