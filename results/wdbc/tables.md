# Results for dataset `wdbc`

## Nested cross-validation (mean ± std over outer folds, %; Brier is not scaled)

| Model | Accuracy | ROC-AUC | Sensitivity | Specificity | F1 | Brier | s/fold |
|---|---|---|---|---|---|---|---|
| LR | 97.31 ± 1.31 | 99.45 ± 0.69 | 94.04 ± 3.74 | 99.26 ± 0.72 | 96.27 ± 1.88 | 0.0237 | 0.10 |
| SVM-RBF | 97.54 ± 1.42 | 99.55 ± 0.51 | 96.22 ± 2.65 | 98.32 ± 1.32 | 96.68 ± 1.91 | 0.0191 | 0.14 |
| kNN | 96.66 ± 1.37 | 98.98 ± 0.69 | 92.30 ± 4.10 | 99.25 ± 0.89 | 95.33 ± 2.01 | 0.0310 | 0.07 |
| RF | 95.78 ± 2.18 | 98.98 ± 0.90 | 93.25 ± 5.13 | 97.29 ± 2.08 | 94.24 ± 3.04 | 0.0328 | 2.52 |
| GB | 95.61 ± 1.91 | 99.21 ± 0.54 | 92.93 ± 4.15 | 97.20 ± 1.97 | 94.01 ± 2.64 | 0.0311 | 2.03 |
| MLP | 96.89 ± 1.49 | 99.25 ± 0.52 | 94.34 ± 3.75 | 98.41 ± 1.39 | 95.75 ± 2.10 | 0.0232 | 2.15 |

### Corrected 95% confidence intervals for mean accuracy (%)

| Model | Mean | 95% CI |
|---|---|---|
| LR | 97.31 | 95.73 to 98.88 |
| SVM-RBF | 97.54 | 95.82 to 99.25 |
| kNN | 96.66 | 95.00 to 98.32 |
| RF | 95.78 | 93.15 to 98.42 |
| GB | 95.61 | 93.30 to 97.91 |
| MLP | 96.89 | 95.10 to 98.69 |

### Pairwise corrected resampled t-tests (15 outer folds; Holm-adjusted across 15 pairs)

**acc**: 0 of 15 pairs have raw p < 0.05, 0 survive Holm correction.

| Pair | Mean diff (points) | t | p | p (Holm) |
|---|---|---|---|---|
| LR vs GB | +1.70 | 1.96 | 0.070 | 1.000 |
| SVM-RBF vs GB | +1.93 | 1.92 | 0.076 | 1.000 |
| GB vs MLP | -1.29 | -1.51 | 0.153 | 1.000 |
| kNN vs GB | +1.06 | 1.26 | 0.230 | 1.000 |
| SVM-RBF vs RF | +1.76 | 1.26 | 0.230 | 1.000 |
| LR vs RF | +1.52 | 1.15 | 0.271 | 1.000 |

Friedman test over folds: chi2 = 17.99, p = 0.003

**auc**: 1 of 15 pairs have raw p < 0.05, 0 survive Holm correction.

| Pair | Mean diff (points) | t | p | p (Holm) |
|---|---|---|---|---|
| SVM-RBF vs kNN | +0.57 | 2.97 | 0.010 | 0.152 |
| LR vs kNN | +0.46 | 1.65 | 0.121 | 1.000 |
| SVM-RBF vs GB | +0.34 | 1.62 | 0.127 | 1.000 |
| SVM-RBF vs MLP | +0.30 | 1.60 | 0.133 | 1.000 |
| kNN vs GB | -0.22 | -1.35 | 0.197 | 1.000 |
| SVM-RBF vs RF | +0.57 | 1.15 | 0.268 | 1.000 |

Friedman test over folds: chi2 = 28.37, p = 0.000

Accuracy ranking: SVM-RBF > LR > MLP > kNN > RF > GB

## Standardisation ablation (accuracy %, default hyperparameters)

| Model | Scaled | Raw | Loss |
|---|---|---|---|
| LR | 97.60 | 95.02 | 2.58 |
| SVM | 97.60 | 91.68 | 5.92 |
| kNN | 96.66 | 93.03 | 3.63 |

## Top-k feature ablation (logistic regression)

| k | Accuracy % | AUC % |
|---|---|---|
| 3 | 93.73 ± 1.91 | 98.68 |
| 5 | 94.32 ± 2.05 | 98.82 |
| 10 | 95.14 ± 2.10 | 98.86 |
| 15 | 94.79 ± 2.06 | 99.18 |
| 20 | 97.54 ± 1.42 | 99.53 |
| 30 | 97.60 ± 1.31 | 99.46 |

## Sensitivity-targeted threshold (fixed hyperparameters, %)

| Model | Threshold | Sensitivity | Specificity | Accuracy |
|---|---|---|---|---|
| LR | 0.5 | 95.12 ± 3.71 | 99.07 ± 0.87 | 97.60 ± 1.31 |
| LR | targeted | 98.11 ± 1.84 | 90.19 ± 3.67 | 93.14 ± 2.16 |
| SVM-RBF | 0.5 | 95.59 ± 2.82 | 98.22 ± 1.55 | 97.24 ± 1.41 |
| SVM-RBF | targeted | 97.80 ± 2.08 | 90.94 ± 4.60 | 93.50 ± 2.22 |

## Logistic-regression coefficient stability (15 folds)

| Feature | Mean coef | Same sign | In top 5 |
|---|---|---|---|
| worst texture | 1.20 ± 0.19 | 15/15 | 14/15 |
| radius error | 1.19 ± 0.08 | 15/15 | 15/15 |
| worst radius | 0.96 ± 0.07 | 15/15 | 9/15 |
| worst area | 0.92 ± 0.06 | 15/15 | 6/15 |
| area error | 0.91 ± 0.08 | 15/15 | 8/15 |
| mean concave points | 0.89 ± 0.11 | 15/15 | 7/15 |
| worst concave points | 0.89 ± 0.08 | 15/15 | 4/15 |
| worst concavity | 0.84 ± 0.13 | 15/15 | 3/15 |
| worst symmetry | 0.81 ± 0.19 | 15/15 | 4/15 |
| worst perimeter | 0.78 ± 0.06 | 15/15 | 0/15 |

## Learning curves: mean accuracy % (30 random splits, fixed hyperparameters)

| Model | 30 | 60 | 120 | 240 | full |
|---|---|---|---|---|---|
| LR | 94.27 | 95.88 | 97.34 | 97.46 | 98.13 |
| SVM-RBF | 91.32 | 93.98 | 96.17 | 96.46 | 97.69 |
| kNN | 91.52 | 93.27 | 94.97 | 95.38 | 96.46 |
| RF | 92.51 | 93.27 | 94.47 | 95.18 | 96.05 |
| GB | 89.42 | 90.29 | 91.64 | 93.74 | 95.82 |
| MLP | 92.84 | 94.53 | 96.11 | 96.49 | 97.57 |

Share of splits where each model is most accurate (ties count for all), size `60`: LR 60%, SVM-RBF 27%, MLP 20%, kNN 17%, RF 10%, GB 10%

Share of splits where each model is most accurate (ties count for all), size `full`: LR 63%, SVM-RBF 37%, MLP 23%, RF 10%, kNN 7%, GB 3%

At full size SVM beats LR in 23% of splits, ties in 20%, loses in 57%.
