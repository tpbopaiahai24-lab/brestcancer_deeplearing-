# Breast Histopathology Research Workflow

This repository includes a **separate, local-only image research workflow** for labeled breast histopathology tiles. It complements the original WDBC small-tabular-data benchmark without changing the original benchmark or its results.

## What it does

- Loads a ZIP of image tiles plus a CSV manifest (`image_path`, `patient_id`, `label`).
- Requires patient identifiers and keeps all images from a patient in only one train, validation, or test partition.
- Fine-tunes an ImageNet-pretrained EfficientNetB0, with early stopping and optional backbone fine-tuning.
- Aggregates tile probabilities to patient-level predictions, calibrates probability scores on validation patients, and reports held-out patient metrics with patient-bootstrap intervals.
- Offers low-confidence and training-reference distance flags for human review, plus Grad-CAM overlays as exploratory review cues.
- Saves trained image models and aggregate experiment metrics separately under `results/histopathology/`.

This app accepts **image tiles**, not native whole-slide files. Whole-slide tile extraction and quality control should happen in a separate documented preprocessing workflow. ImageNet weights may need to download the first time the model is built.

## Run locally

From a PowerShell terminal at the repository root:

```powershell
.\.venv-dl\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run histopathology_app.py
```

The existing tabular app remains available with `streamlit run app.py`. The histopathology app is intentionally a separate local entry point; do not deploy it publicly or upload clinical data to the public tabular demo.

## Dataset format

Create a ZIP with images and a CSV whose paths are relative to the ZIP root:

```csv
image_path,patient_id,label
images/patient_001/tile_001.png,patient_001,benign
images/patient_001/tile_002.png,patient_001,benign
images/patient_002/tile_001.png,patient_002,malignant
```

Use de-identified public research data and follow its license and access terms. Each patient must have a consistent label, and each class needs at least five distinct patients for the built-in grouped splitting strategy. The app rejects unsafe ZIP paths and oversized image collections.

BreaKHis is one possible research dataset; review the [official dataset page](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-BreakHis/) for its content and terms. Its images are clustered within a relatively small number of patients, so patient-level separation is essential.

## Results and limitations

The validation partition controls early stopping and scalar temperature calibration. The held-out test partition is evaluated at the patient level after averaging tile probabilities. The reported percentile intervals resample patients, not tiles. With small cohorts, intervals can be wide and unstable. Training-reference distance and confidence thresholds are **review heuristics**, not validated out-of-distribution or uncertainty detectors. Grad-CAM maps are visual clues, not explanations of biological reasoning.

**Research prototype only. Not a medical device, diagnostic tool, or clinical decision-support system.** It has not been prospectively evaluated with pathologists, externally validated, or assessed for clinical benefit. A qualified clinician must make any real clinical interpretation. Before considering clinical use, conduct external, multi-site validation, calibration and subgroup analyses, a pathologist reader study, privacy/security review, and applicable regulatory review. Reporting resources include [TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378) and [DECIDE-AI](https://www.bmj.com/content/377/bmj-2022-070904).
