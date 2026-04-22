"""
Model complexity and bias-variance trade-off analysis.
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


def dt_complexity_curve(X_train, y_train, X_test, y_test, max_depths=range(1, 21), save_dir="plots"):
    """Vary Decision Tree max_depth and plot train vs test accuracy."""
    os.makedirs(save_dir, exist_ok=True)
    train_scores, test_scores = [], []
    for d in max_depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=42)
        dt.fit(X_train, y_train)
        train_scores.append(accuracy_score(y_train, dt.predict(X_train)))
        test_scores.append(accuracy_score(y_test, dt.predict(X_test)))

    plt.figure(figsize=(8, 5))
    plt.plot(list(max_depths), train_scores, "o-", label="Train")
    plt.plot(list(max_depths), test_scores, "o-", label="Test")
    plt.xlabel("Max Depth")
    plt.ylabel("Accuracy")
    plt.title("Decision Tree: Complexity vs Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dt_complexity.png"))
    plt.close()
    return train_scores, test_scores


def mlp_complexity_curve(X_train, y_train, X_test, y_test, save_dir="plots"):
    """Vary MLP hidden layer sizes and plot train vs test accuracy."""
    os.makedirs(save_dir, exist_ok=True)
    configs = [(32,), (64,), (128,), (64, 32), (128, 64), (256, 128)]
    labels = [str(c) for c in configs]
    train_scores, test_scores = [], []
    for cfg in configs:
        mlp = MLPClassifier(hidden_layer_sizes=cfg, max_iter=300, random_state=42)
        mlp.fit(X_train, y_train)
        train_scores.append(accuracy_score(y_train, mlp.predict(X_train)))
        test_scores.append(accuracy_score(y_test, mlp.predict(X_test)))

    plt.figure(figsize=(10, 5))
    x = range(len(configs))
    plt.bar([i - 0.15 for i in x], train_scores, 0.3, label="Train")
    plt.bar([i + 0.15 for i in x], test_scores, 0.3, label="Test")
    plt.xticks(list(x), labels, rotation=45)
    plt.ylabel("Accuracy")
    plt.title("MLP: Complexity vs Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "mlp_complexity.png"))
    plt.close()
    return train_scores, test_scores
