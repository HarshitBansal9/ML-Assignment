"""
Continual learning: adapt Dataset 1-trained models to Dataset 2 by fine-tuning
(MLP) or retraining on the new distribution while preserving hyperparameters
(Decision Tree, SVM — neither supports true online updates).
"""
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC


def continual_learn_mlp(model, X_train_d2, y_train_d2, extra_iter=200):
    """Warm-start the existing MLP and keep training on D2."""
    model.set_params(warm_start=True, max_iter=extra_iter)
    model.fit(X_train_d2, y_train_d2)
    return model


def continual_learn_decision_tree(model, X_train_d2, y_train_d2):
    """Retrain a fresh DT on D2 using the parent model's hyperparameters."""
    params = model.get_params()
    fresh = DecisionTreeClassifier(
        max_depth=params.get("max_depth"),
        min_samples_split=params.get("min_samples_split", 2),
        criterion=params.get("criterion", "gini"),
        random_state=42,
    )
    fresh.fit(X_train_d2, y_train_d2)
    return fresh


def continual_learn_svm(model, X_train_d2, y_train_d2):
    """Retrain a fresh SVM on D2 using the parent model's hyperparameters."""
    params = model.get_params()
    fresh = SVC(
        kernel=params.get("kernel", "rbf"),
        C=params.get("C", 1.0),
        gamma=params.get("gamma", "scale"),
        probability=True,
        random_state=42,
    )
    fresh.fit(X_train_d2, y_train_d2)
    return fresh
