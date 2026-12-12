"""Model zoo. Every pipeline starts with a median imputer (a no-op on complete data)."""
from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_NAMES = ["LR", "SVM-RBF", "kNN", "RF", "GB", "MLP"]


def _imp():
    return SimpleImputer(strategy="median")


def tuned_models():
    """name -> (pipeline, hyperparameter grid). Grids are tuned inside each training fold."""
    return {
        "LR": (make_pipeline(_imp(), StandardScaler(), LogisticRegression(max_iter=2000)),
               {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "SVM-RBF": (make_pipeline(_imp(), StandardScaler(), SVC(probability=True, random_state=0)),
                    {"svc__C": [1, 10], "svc__gamma": ["scale", 0.01]}),
        "kNN": (make_pipeline(_imp(), StandardScaler(), KNeighborsClassifier()),
                {"kneighborsclassifier__n_neighbors": [3, 5, 9, 15]}),
        "RF": (make_pipeline(_imp(), RandomForestClassifier(n_estimators=200, random_state=0)),
               {"randomforestclassifier__max_depth": [None, 6],
                "randomforestclassifier__min_samples_leaf": [1, 3]}),
        "GB": (make_pipeline(_imp(), GradientBoostingClassifier(random_state=0)),
               {"gradientboostingclassifier__max_depth": [2, 3],
                "gradientboostingclassifier__learning_rate": [0.05, 0.1]}),
        "MLP": (make_pipeline(_imp(), StandardScaler(), MLPClassifier(max_iter=800, random_state=0)),
                {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16)],
                 "mlpclassifier__alpha": [1e-3, 1e-1]}),
    }


def fixed_models():
    """name -> factory for models with fixed, untuned hyperparameters (learning curves, thresholds)."""
    return {
        "LR": lambda: make_pipeline(_imp(), StandardScaler(), LogisticRegression(max_iter=2000, C=1)),
        "SVM-RBF": lambda: make_pipeline(_imp(), StandardScaler(),
                                         SVC(C=10, probability=True, random_state=0)),
        "kNN": lambda: make_pipeline(_imp(), StandardScaler(), KNeighborsClassifier(9)),
        "RF": lambda: make_pipeline(_imp(), RandomForestClassifier(200, random_state=0)),
        "GB": lambda: make_pipeline(_imp(), GradientBoostingClassifier(random_state=0)),
        "MLP": lambda: make_pipeline(_imp(), StandardScaler(),
                                     MLPClassifier((32, 16), alpha=1e-3, max_iter=800, random_state=0)),
    }
