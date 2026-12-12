<div align="center">

# WDBC Benchmark & Deep Learning Lab

**A reproducible study of classifier ranking stability on small medical tabular datasets, with an interactive lab for training and evaluating neural networks on your own CSV data.**

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/Deep%20Learning-TensorFlow-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Overview

This project combines two related tools:

- **Traditional benchmark:** six classifiers evaluated on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset and the original Wisconsin breast cancer dataset. The research workflow includes nested cross-validation, paired statistical tests, confidence intervals, feature and scaling studies, calibration, ROC and learning curves, and result verification.
- **Interactive tabular deep-learning app:** upload a CSV, explore and prepare data, train a configurable DNN or experimental 1D-CNN, review test-set metrics, and predict on new rows.
- **Separate histopathology research app:** locally train and evaluate an ImageNet-pretrained EfficientNetB0 on image tiles with strict patient-level splits, patient-level metrics, validation calibration, human-review flags, and Grad-CAM visual cues.
- **Separate breast imaging report companion:** locally organize the radiologist’s written mammogram, breast ultrasound, or breast MRI report, quote its stated assessment and follow-up, and provide a small set of general term notes and clinician questions. It does not create a diagnosis or treatment plan.

The app supports binary and multiclass classification. Preprocessing is fitted on training data only, and the target is excluded from model inputs. The DNN is the default; the 1D-CNN is an experimental option for tabular features and should not be assumed to perform better.

> **Research software only.** This project is not a medical device and must not be used to make clinical decisions.

## Research figures

<div align="center">

| Out-of-fold ROC | Out-of-fold calibration |
|:---:|:---:|
| ![ROC curves for the traditional benchmark](results/wdbc/figures/fig_roc.png) | ![Calibration curves for the traditional benchmark](results/wdbc/figures/fig_calibration.png) |

</div>

## Start the interactive app

Use Python 3.14 on Windows for the TensorFlow version specified by this project. Run these commands in PowerShell from the project folder:

```powershell
py -3.14 -m venv .venv-dl
.\.venv-dl\Scripts\python.exe -m pip install --upgrade pip
.\.venv-dl\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-dl\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. The dashboard walks through dataset selection, exploration, configuration, training, evaluation, prediction, and comparison with the traditional benchmark.

### App workflow

1. Choose the bundled WDBC data or upload a CSV.
2. Inspect row and column counts, feature types, missing values, duplicates, and target balance.
3. Select a target and input features, then set the holdout split and DNN or 1D-CNN options.
4. Train with validation monitoring and optional early stopping.
5. Review accuracy, precision, recall, F1, ROC-AUC when applicable, confusion matrix, classification report, training curves, and timing.
6. Upload feature-only rows or enter one observation manually; download the resulting predictions.

Saved deep-learning run artifacts are written under `results/deep_learning/`. Model files and per-row prediction exports are ignored by Git by default so local data products are not published accidentally.

## Breast histopathology image research app

Run this workflow separately and locally; it is intentionally not part of the public Streamlit demo. See [HISTOPATHOLOGY_RESEARCH.md](HISTOPATHOLOGY_RESEARCH.md) for the image ZIP and manifest format, dataset guidance, and limitations.

```powershell
.\.venv-dl\Scripts\python.exe -m streamlit run histopathology_app.py --server.address 127.0.0.1
```

Do not upload identifiable clinical images. This research prototype is not for diagnosis or patient-care decisions.

## Breast imaging report companion

This separate **local-only** clinician workspace handles text-based mammography, breast ultrasound, and breast MRI reports. It can accept a one-row pseudonymized case-context CSV, organize the radiologist’s report, check which common headings were detected, and compare wording with a prior report. Clinicians can enter their own assessment, plan, and patient-facing explanation into a clearly labeled case brief. It does not read images, label a scan normal/abnormal, or autonomously diagnose or recommend treatment. Uploads are processed in memory and not sent to an AI service; do not use the public hosted app for patient data. See [BREAST_REPORT_COMPANION.md](BREAST_REPORT_COMPANION.md) for the allowed case CSV fields and limits. Scanned PDFs need a reviewed text transcription because OCR is not built in.

```powershell
.\.venv-dl\Scripts\python.exe -m streamlit run report_companion_app.py --server.address 127.0.0.1
```

See [BREAST_REPORT_COMPANION.md](BREAST_REPORT_COMPANION.md) for the file formats, workflow, and limits. Report sections and modality terminology are based on the wording of the source report; ACR describes standardized findings, final assessment, and management recommendations for breast imaging ([ACR BI-RADS](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS)).

## Reproduce the traditional benchmark

Install the base research dependencies with `python -m pip install -r requirements.txt`. The full benchmark runner is:

```powershell
python run_all.py --dataset wdbc --stage all
python run_all.py --dataset original --stage all
python verify.py results
```

To run the unit suite:

```powershell
python -m unittest discover -s tests -v
```

A shorter smoke run is available with `python run_all.py --dataset wdbc --stage all --quick --out results_quick`. For the complete two-dataset workflow, `make all` runs both datasets and verification on systems with `make` installed.

## Evaluation and interpretation

The benchmark and interactive app answer different questions, so their scores should not be compared as if they came from the same experiment:

- Traditional ML results use repeated nested cross-validation, with tuning isolated inside each outer training fold.
- Deep-learning results use a user-selected train/test holdout and a validation subset for training control.
- The comparison panel labels these protocols and is descriptive. It does not establish that one family of models is superior.
- Learning curves and threshold analyses intentionally use fixed hyperparameters; their results are not interchangeable with tuned nested-CV results.
- The pooled out-of-fold ROC AUC shown in a figure may differ slightly from the fold-averaged AUC in a table.
- WDBC and the original Wisconsin dataset are related datasets, not independent external clinical validations.

## Project structure

```text
app.py                         Streamlit tabular deep-learning dashboard
histopathology_app.py           Local-only breast histopathology research app
report_companion_app.py          Local-only breast report explainer
report_companion/                report text extraction and section matching
BREAST_REPORT_COMPANION.md      report workflow, data handling, and limitations
histopathology/                 image loading, patient splits, EfficientNet, evaluation
HISTOPATHOLOGY_RESEARCH.md      image data contract, run instructions, and limitations
deep_learning/                 preprocessing, DNN/CNN, training, evaluation, prediction
wdbc/                          traditional models, nested CV, analyses, figures, reports
data/                          original Wisconsin dataset and accompanying description
results/
  wdbc/                        WDBC benchmark metrics, tables, and figures
  original/                    original-dataset benchmark metrics, tables, and figures
  deep_learning/               local tabular model artifacts (generated at runtime)
  histopathology/              local image models and aggregate metrics (generated at runtime)
tests/                         benchmark, tabular-DL, and image-workflow unit tests
run_all.py                     traditional benchmark command-line runner
verify.py                      published/reference result checks
requirements.txt               runtime and research dependencies
```

## Models and methodology

**Traditional classifiers:** Logistic Regression, RBF SVM, k-Nearest Neighbors, Random Forest, Gradient Boosting, and MLP.

**Deep-learning architectures:** configurable dense neural network (default) and experimental one-dimensional convolutional network. The app handles numerical and categorical input through imputation, scaling, and encoding; transformations are learned on training data and reused for validation, test, and prediction data.

**Benchmark safeguards:** preprocessing and feature selection are part of training-fold pipelines; hyperparameters are selected within the inner CV loop; paired comparisons use the same outer folds; the original dataset's repeated sample codes are group-aware in splitting; fixed seeds are used where supported.

## Data and citation

WDBC is loaded from scikit-learn's bundled dataset. The original Wisconsin dataset and its citation details are in `data/breast-cancer-wisconsin.data` and `data/breast-cancer-wisconsin.names`. Please retain the UCI attribution request in the `.names` file when redistributing the data.

The benchmark paper is *How Stable Are Classifier Rankings on Small Medical Tabular Data?* See the project source and included result tables for the exact run outputs and analysis details.

## License

Released under the [MIT License](LICENSE).

