"""
Binary classifiers for FREQUENT_ED_USER: Decision Tree, SVM, MLP.
Includes lightweight GridSearchCV wrappers, evaluation metrics, persistence,
and ROC plotting for a binary target.

Grids are intentionally small — the dataset has ~1k patient rows per period
and ~10 features, so a wide search blows up wall time without moving the
score much.
"""
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
)


# ── Grids ───────────────────────────────────────────────
DT_GRID = {
    "max_depth": [3, 5, 8, 12, None],
    "min_samples_split": [2, 5, 10],
    "criterion": ["gini", "entropy"],
}
SVM_GRID = {
    "C": [0.5, 1.0, 5.0],
    "kernel": ["rbf", "linear"],
    "gamma": ["scale"],
}
MLP_GRID = {
    "hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
    "alpha": [1e-4, 1e-3],
    "learning_rate_init": [1e-3],
}


def default_models():
    """Unfitted default models — useful for quick smoke tests or baselines."""
    return {
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "NeuralNetwork": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500, random_state=42,
        ),
    }


def tuned_models(X_train, y_train, cv=3, scoring="f1", verbose=0):
    """
    Run GridSearchCV for DT, SVM, MLP; return a dict of best fitted estimators.
    Each is already refit on all of X_train by GridSearchCV.
    """
    searches = {
        "DecisionTree": GridSearchCV(
            DecisionTreeClassifier(random_state=42),
            DT_GRID, cv=cv, scoring=scoring, n_jobs=-1, verbose=verbose,
        ),
        "SVM": GridSearchCV(
            SVC(probability=True, random_state=42),
            SVM_GRID, cv=cv, scoring=scoring, n_jobs=-1, verbose=verbose,
        ),
        "NeuralNetwork": GridSearchCV(
            MLPClassifier(max_iter=500, random_state=42),
            MLP_GRID, cv=cv, scoring=scoring, n_jobs=-1, verbose=verbose,
        ),
    }
    best = {}
    for name, gs in searches.items():
        gs.fit(X_train, y_train)
        best[name] = gs.best_estimator_
        if verbose:
            print(f"  [{name}] best params: {gs.best_params_} "
                  f"(CV {scoring}={gs.best_score_:.4f})")
    return best


def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Binary-classification metrics. Positive class = 1 (FREQUENT_ED_USER)."""
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }


def save_model(model, name, save_dir="models"):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}.joblib")
    joblib.dump(model, path)
    return path


def load_model(name, save_dir="models"):
    return joblib.load(os.path.join(save_dir, f"{name}.joblib"))


def plot_roc_curves(models_dict, X_test, y_test, name="Dataset", save_dir="plots"):
    """Binary ROC: one curve per model on the positive class."""
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(7, 5))

    for mname, model in models_dict.items():
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            score = model.decision_function(X_test)
        else:
            continue
        fpr, tpr, _ = roc_curve(y_test, score)
        plt.plot(fpr, tpr, label=f"{mname} (AUC={auc(fpr, tpr):.3f})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves — {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"roc_{name}.png"))
    plt.close()
