# Results for dataset `original`

## Nested cross-validation (mean ± std over outer folds, %; Brier is not scaled)

| Model | Accuracy | ROC-AUC | Sensitivity | Specificity | F1 | Brier | s/fold |
|---|---|---|---|---|---|---|---|
| LR | 96.47 ± 1.51 | 99.44 ± 0.31 | 94.20 ± 4.29 | 97.67 ± 1.15 | 94.81 ± 2.31 | 0.0273 | 0.11 |
| SVM-RBF | 96.80 ± 1.32 | 99.44 ± 0.31 | 95.71 ± 3.46 | 97.38 ± 1.22 | 95.36 ± 1.96 | 0.0260 | 0.14 |
| kNN | 96.61 ± 1.63 | 98.80 ± 0.87 | 95.57 ± 3.91 | 97.16 ± 1.41 | 95.09 ± 2.41 | 0.0272 | 0.10 |
| RF | 96.71 ± 1.34 | 99.15 ± 0.45 | 96.26 ± 3.15 | 96.95 ± 1.49 | 95.27 ± 1.95 | 0.0281 | 2.06 |
| GB | 96.23 ± 1.59 | 99.11 ± 0.48 | 94.88 ± 4.14 | 96.95 ± 1.44 | 94.53 ± 2.36 | 0.0310 | 0.77 |
| MLP | 96.90 ± 1.14 | 99.34 ± 0.40 | 97.09 ± 2.46 | 96.80 ± 1.40 | 95.57 ± 1.62 | 0.0261 | 2.64 |

### Corrected 95% confidence intervals for mean accuracy (%)

| Model | Mean | 95% CI |
|---|---|---|
| LR | 96.47 | 94.65 to 98.30 |
| SVM-RBF | 96.80 | 95.21 to 98.40 |
| kNN | 96.61 | 94.65 to 98.58 |
| RF | 96.71 | 95.09 to 98.33 |
| GB | 96.23 | 94.32 to 98.15 |
| MLP | 96.90 | 95.52 to 98.27 |

### Pairwise corrected resampled t-tests (15 outer folds; Holm-adjusted across 15 pairs)

**acc**: 0 of 15 pairs have raw p < 0.05, 0 survive Holm correction.

| Pair | Mean diff (points) | t | p | p (Holm) |
|---|---|---|---|---|
| RF vs GB | +0.48 | 0.96 | 0.352 | 1.000 |
| SVM-RBF vs GB | +0.57 | 0.88 | 0.393 | 1.000 |
| LR vs SVM-RBF | -0.33 | -0.74 | 0.473 | 1.000 |
| GB vs MLP | -0.67 | -0.74 | 0.474 | 1.000 |
| LR vs MLP | -0.43 | -0.54 | 0.595 | 1.000 |
| SVM-RBF vs kNN | +0.19 | 0.49 | 0.630 | 1.000 |

Friedman test over folds: chi2 = 6.39, p = 0.270

**auc**: 0 of 15 pairs have raw p < 0.05, 0 survive Holm correction.

| Pair | Mean diff (points) | t | p | p (Holm) |
|---|---|---|---|---|
| SVM-RBF vs GB | +0.32 | 2.11 | 0.053 | 0.800 |
| LR vs GB | +0.33 | 2.08 | 0.056 | 0.800 |
| SVM-RBF vs RF | +0.29 | 1.99 | 0.066 | 0.861 |
| LR vs RF | +0.29 | 1.95 | 0.072 | 0.865 |
| LR vs kNN | +0.64 | 1.61 | 0.131 | 1.000 |
| SVM-RBF vs kNN | +0.64 | 1.60 | 0.131 | 1.000 |

Friedman test over folds: chi2 = 34.14, p = 0.000

Accuracy ranking: MLP > SVM-RBF > RF > kNN > LR > GB

## Standardisation ablation (accuracy %, default hyperparameters)

| Model | Scaled | Raw | Loss |
|---|---|---|---|
| LR | 96.52 | 96.47 | 0.05 |
| SVM | 96.76 | 96.76 | 0.00 |
| kNN | 96.71 | 97.00 | -0.29 |

## Top-k feature ablation (logistic regression)

| k | Accuracy % | AUC % |
|---|---|---|
| 3 | 95.42 ± 1.34 | 99.22 |
| 5 | 96.23 ± 1.51 | 99.43 |
| 9 | 96.52 ± 1.68 | 99.45 |

## Sensitivity-targeted threshold (fixed hyperparameters, %)

| Model | Threshold | Sensitivity | Specificity | Accuracy |
|---|---|---|---|---|
| LR | 0.5 | 94.74 ± 4.75 | 97.45 ± 1.06 | 96.52 ± 1.68 |
| LR | targeted | 97.64 ± 3.04 | 96.44 ± 1.51 | 96.85 ± 1.24 |
| SVM-RBF | 0.5 | 94.59 ± 3.23 | 96.58 ± 1.64 | 95.90 ± 1.17 |
| SVM-RBF | targeted | 98.48 ± 1.84 | 92.72 ± 3.92 | 94.70 ± 2.47 |

## Logistic-regression coefficient stability (15 folds)

| Feature | Mean coef | Same sign | In top 3 |
|---|---|---|---|
| bare_nuclei | 1.44 ± 0.13 | 15/15 | 15/15 |
| clump_thickness | 1.32 ± 0.15 | 15/15 | 15/15 |
| bland_chromatin | 0.90 ± 0.14 | 15/15 | 8/15 |
| cell_shape_uniformity | 0.82 ± 0.16 | 15/15 | 5/15 |
| mitoses | 0.71 ± 0.11 | 15/15 | 1/15 |
| marginal_adhesion | 0.57 ± 0.22 | 15/15 | 1/15 |
| normal_nucleoli | 0.47 ± 0.12 | 15/15 | 0/15 |
| cell_size_uniformity | 0.28 ± 0.19 | 14/15 | 0/15 |
| epithelial_cell_size | 0.16 ± 0.15 | 14/15 | 0/15 |

## Learning curves: mean accuracy % (30 random splits, fixed hyperparameters)

| Model | 30 | 60 | 120 | 240 | full |
|---|---|---|---|---|---|
| LR | 95.83 | 96.12 | 96.38 | 96.57 | 96.69 |
| SVM-RBF | 95.71 | 95.42 | 95.38 | 95.62 | 95.83 |
| kNN | 93.82 | 95.45 | 96.07 | 96.57 | 96.91 |
| RF | 95.28 | 95.88 | 96.10 | 96.62 | 97.22 |
| GB | 90.75 | 92.43 | 94.61 | 95.54 | 96.22 |
| MLP | 96.31 | 96.17 | 96.53 | 96.67 | 96.34 |

Share of splits where each model is most accurate (ties count for all), size `60`: MLP 50%, LR 37%, RF 23%, SVM-RBF 20%, kNN 17%, GB 3%

Share of splits where each model is most accurate (ties count for all), size `full`: RF 77%, kNN 43%, LR 37%, MLP 27%, GB 10%, SVM-RBF 3%

At full size SVM beats LR in 13% of splits, ties in 27%, loses in 60%.
