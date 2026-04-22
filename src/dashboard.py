"""
Streamlit dashboard for the emergency-risk ML pipeline.
Run with: streamlit run src/dashboard.py
"""
import os
import sys
import joblib

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loading import load_csv, build_patient_level_dataset
from src.feature_engineering import prepare_splits, split_xy, apply_scaler, TARGET_COL
from src.temporal_split import temporal_split, create_splits
from src.eda import compare_datasets, target_prevalence


st.set_page_config(page_title="Emergency-Risk ML Pipeline", layout="wide")
st.title("Clinical Emergency-Risk Prediction under Temporal Shift")
st.caption("BITS F464 Machine Learning — Assignment 2")


MODEL_NAMES = ["DecisionTree", "SVM", "NeuralNetwork"]


@st.cache_data(show_spinner=True)
def _load_patient_df():
    tables = load_csv("csv")
    df = build_patient_level_dataset(tables)
    return df, tables


@st.cache_data(show_spinner=True)
def _build_splits(_df):
    d1, d2 = temporal_split(_df, date_col="FIRST_ENCOUNTER", cutoff_date="2015-01-01")
    d1_train, d1_test = create_splits(d1, TARGET_COL)
    d2_train, d2_test = create_splits(d2, TARGET_COL)

    X_train_d1, X_test_d1, y_train_d1, y_test_d1, kept, scaler = prepare_splits(
        d1_train, d1_test,
    )
    X_d2_train_raw, y_train_d2 = split_xy(d2_train)
    X_d2_test_raw, y_test_d2 = split_xy(d2_test)
    X_train_d2 = apply_scaler(X_d2_train_raw, kept, scaler)
    X_test_d2 = apply_scaler(X_d2_test_raw, kept, scaler)

    return {
        "d1": d1, "d2": d2,
        "X_train_d1": X_train_d1, "X_test_d1": X_test_d1,
        "y_train_d1": y_train_d1, "y_test_d1": y_test_d1,
        "X_train_d2": X_train_d2, "X_test_d2": X_test_d2,
        "y_train_d2": y_train_d2, "y_test_d2": y_test_d2,
        "kept": kept,
    }


def _binary_metrics(model, X, y):
    y_pred = model.predict(X)
    return {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1": f1_score(y, y_pred, zero_division=0),
    }


def _confusion_fig(model, X, y, title):
    cm = confusion_matrix(y, model.predict(X), labels=[0, 1])
    fig = px.imshow(
        cm, x=["Low risk", "High risk"], y=["Low risk", "High risk"],
        labels=dict(x="Predicted", y="Actual", color="Count"),
        title=title, text_auto=True, aspect="auto",
        color_continuous_scale="Blues",
    )
    return fig


def _roc_fig(models, X, y, title):
    fig = go.Figure()
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(X)[:, 1]
        elif hasattr(model, "decision_function"):
            score = model.decision_function(X)
        else:
            continue
        fpr, tpr, _ = roc_curve(y, score)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"{name} (AUC={auc(fpr, tpr):.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(dash="dash", color="gray"), name="Random"))
    fig.update_layout(title=title, xaxis_title="FPR", yaxis_title="TPR")
    return fig


def _load_models(suffix=""):
    loaded = {}
    for name in MODEL_NAMES:
        path = os.path.join("models", f"{name}{suffix}.joblib")
        if os.path.exists(path):
            loaded[name] = joblib.load(path)
    return loaded


# ── Load once ──
try:
    patient_df, tables = _load_patient_df()
    S = _build_splits(patient_df)
except Exception as e:
    st.error(f"Failed to build dataset: {e}")
    st.stop()


st.sidebar.header("Sections")
section = st.sidebar.radio("", [
    "Data Overview",
    "EDA",
    "Model Training & Evaluation",
    "Cross-Dataset Evaluation",
    "Complexity Analysis",
    "Continual Learning",
    "Feature Importance",
])


# ── Data Overview ──
if section == "Data Overview":
    st.header("Data Overview")

    st.subheader("Raw tables")
    st.dataframe(pd.DataFrame([
        {"Table": n, "Rows": t.shape[0], "Columns": t.shape[1]}
        for n, t in tables.items()
    ]), use_container_width=True)

    st.subheader("Patient-level dataset")
    st.dataframe(patient_df.head(50), use_container_width=True)
    st.caption(f"Shape: {patient_df.shape[0]} patients × {patient_df.shape[1]} columns")

    c1, c2 = st.columns(2)
    p1 = target_prevalence(S["d1"], "Dataset 1")
    p2 = target_prevalence(S["d2"], "Dataset 2")
    c1.metric("Dataset 1 (pre-2015)", f"{p1['n']} patients",
              f"{p1['rate']*100:.1f}% high risk")
    c2.metric("Dataset 2 (2015+)", f"{p2['n']} patients",
              f"{p2['rate']*100:.1f}% high risk")


# ── EDA ──
elif section == "EDA":
    st.header("Exploratory Data Analysis")
    tab1, tab2, tab3 = st.tabs(["Class Balance", "Feature Distributions", "Drift"])

    with tab1:
        c1, c2 = st.columns(2)
        for col, (ds_name, ds) in zip([c1, c2],
                                       [("Dataset 1", S["d1"]), ("Dataset 2", S["d2"])]):
            counts = ds[TARGET_COL].value_counts().sort_index()
            labels = {0: "Low risk", 1: "High risk"}
            fig = px.bar(
                x=[labels[i] for i in counts.index], y=counts.values,
                labels={"x": "Class", "y": "Patients"},
                title=f"{ds_name} — FREQUENT_ED_USER",
                color=[labels[i] for i in counts.index],
                color_discrete_map={"Low risk": "#4C78A8", "High risk": "#E45756"},
            )
            col.plotly_chart(fig, use_container_width=True)

    with tab2:
        feature = st.selectbox("Feature", S["kept"])
        c1, c2 = st.columns(2)
        for col, (ds_name, ds) in zip([c1, c2],
                                       [("Dataset 1", S["d1"]), ("Dataset 2", S["d2"])]):
            fig = px.histogram(ds, x=feature, nbins=30,
                               color=TARGET_COL, barmode="overlay",
                               title=f"{ds_name} — {feature}")
            col.plotly_chart(fig, use_container_width=True)

    with tab3:
        drift = compare_datasets(S["d1"], S["d2"], S["kept"])
        st.dataframe(drift.style.format({"D1_mean": "{:.3f}",
                                         "D2_mean": "{:.3f}",
                                         "abs_shift": "{:.3f}"}),
                     use_container_width=True)


# ── Model Training & Evaluation ──
elif section == "Model Training & Evaluation":
    st.header("Model Training & Evaluation on Dataset 1")
    models = _load_models()
    if not models:
        st.warning("No trained models found. Run `python src/pipeline.py` first.")
        st.stop()

    rows = []
    for name, m in models.items():
        train = _binary_metrics(m, S["X_train_d1"], S["y_train_d1"])
        test = _binary_metrics(m, S["X_test_d1"], S["y_test_d1"])
        rows.append({"Model": name,
                     "Train Acc": train["Accuracy"], "Train F1": train["F1"],
                     "Test Acc": test["Accuracy"], "Test Prec": test["Precision"],
                     "Test Recall": test["Recall"], "Test F1": test["F1"]})
    st.dataframe(pd.DataFrame(rows).style.format({c: "{:.3f}" for c in [
        "Train Acc", "Train F1", "Test Acc", "Test Prec", "Test Recall", "Test F1"]}),
        use_container_width=True)

    st.subheader("ROC (D1 test)")
    st.plotly_chart(_roc_fig(models, S["X_test_d1"], S["y_test_d1"], "ROC — D1 test"),
                    use_container_width=True)

    selected = st.selectbox("Per-model details", list(models))
    c1, c2 = st.columns(2)
    c1.plotly_chart(_confusion_fig(models[selected], S["X_test_d1"], S["y_test_d1"],
                                   f"{selected} — D1 test"), use_container_width=True)
    with c2:
        st.subheader("Classification report")
        report = classification_report(
            S["y_test_d1"], models[selected].predict(S["X_test_d1"]),
            zero_division=0, output_dict=True,
        )
        st.dataframe(pd.DataFrame(report).transpose())


# ── Cross-Dataset Evaluation ──
elif section == "Cross-Dataset Evaluation":
    st.header("D1-trained models evaluated on D2")
    models = _load_models()
    if not models:
        st.warning("No trained models found. Run `python src/pipeline.py` first.")
        st.stop()

    rows, chart_rows = [], []
    for name, m in models.items():
        d1 = _binary_metrics(m, S["X_test_d1"], S["y_test_d1"])
        d2 = _binary_metrics(m, S["X_test_d2"], S["y_test_d2"])
        rows.append({"Model": name,
                     "D1 Acc": d1["Accuracy"], "D1 F1": d1["F1"],
                     "D2 Acc": d2["Accuracy"], "D2 F1": d2["F1"],
                     "Δ Acc": d2["Accuracy"] - d1["Accuracy"]})
        chart_rows += [
            {"Model": name, "Split": "D1 test", "Accuracy": d1["Accuracy"], "F1": d1["F1"]},
            {"Model": name, "Split": "D2 test", "Accuracy": d2["Accuracy"], "F1": d2["F1"]},
        ]
    st.dataframe(pd.DataFrame(rows).style.format(
        {c: "{:.3f}" for c in ["D1 Acc", "D1 F1", "D2 Acc", "D2 F1", "Δ Acc"]}),
        use_container_width=True)

    chart = pd.DataFrame(chart_rows)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(chart, x="Model", y="Accuracy", color="Split",
                           barmode="group", title="Accuracy: D1 vs D2"),
                    use_container_width=True)
    c2.plotly_chart(px.bar(chart, x="Model", y="F1", color="Split",
                           barmode="group", title="F1: D1 vs D2"),
                    use_container_width=True)

    st.plotly_chart(_roc_fig(models, S["X_test_d2"], S["y_test_d2"], "ROC — D2 test"),
                    use_container_width=True)


# ── Complexity Analysis ──
elif section == "Complexity Analysis":
    st.header("Complexity & Bias-Variance")
    tabs = st.tabs(["Decision Tree", "MLP"])
    with tabs[0]:
        path = os.path.join("plots", "dt_complexity.png")
        if os.path.exists(path):
            st.image(path)
        else:
            st.info("Run `python src/pipeline.py` to generate this plot.")
        st.markdown(
            "Deeper trees reduce training error but widen the train/test gap; "
            "the sweet spot is where test accuracy plateaus."
        )
    with tabs[1]:
        path = os.path.join("plots", "mlp_complexity.png")
        if os.path.exists(path):
            st.image(path)
        else:
            st.info("Run `python src/pipeline.py` to generate this plot.")
        st.markdown(
            "Hidden-layer size trades capacity against overfitting. With ~1k rows, "
            "wider networks tend to overfit."
        )


# ── Continual Learning ──
elif section == "Continual Learning":
    st.header("Continual Learning")
    base = _load_models()
    cl = _load_models(suffix="_continual")
    if not cl:
        st.warning("Run `python src/pipeline.py` to generate continual-learning models.")
        st.stop()

    rows, chart_rows = [], []
    for name in MODEL_NAMES:
        if name in base and name in cl:
            b = _binary_metrics(base[name], S["X_test_d2"], S["y_test_d2"])
            c = _binary_metrics(cl[name], S["X_test_d2"], S["y_test_d2"])
            rows.append({"Model": name,
                         "Before Acc": b["Accuracy"], "Before F1": b["F1"],
                         "After Acc": c["Accuracy"], "After F1": c["F1"],
                         "Δ Acc": c["Accuracy"] - b["Accuracy"]})
            chart_rows += [
                {"Model": name, "Stage": "Before CL", "Accuracy": b["Accuracy"], "F1": b["F1"]},
                {"Model": name, "Stage": "After CL", "Accuracy": c["Accuracy"], "F1": c["F1"]},
            ]
    st.dataframe(pd.DataFrame(rows).style.format(
        {c: "{:.3f}" for c in ["Before Acc", "Before F1",
                               "After Acc", "After F1", "Δ Acc"]}),
        use_container_width=True)

    chart = pd.DataFrame(chart_rows)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(chart, x="Model", y="Accuracy", color="Stage",
                           barmode="group", title="Accuracy"),
                    use_container_width=True)
    c2.plotly_chart(px.bar(chart, x="Model", y="F1", color="Stage",
                           barmode="group", title="F1"),
                    use_container_width=True)


# ── Feature Importance ──
elif section == "Feature Importance":
    st.header("Feature Importance")
    models = _load_models()
    if "DecisionTree" not in models:
        st.warning("DecisionTree model not found. Run `python src/pipeline.py`.")
        st.stop()

    dt = models["DecisionTree"]
    if hasattr(dt, "feature_importances_"):
        imp = pd.Series(dt.feature_importances_, index=S["X_train_d1"].columns)
        imp = imp.sort_values(ascending=True)
        fig = px.bar(x=imp.values, y=imp.index, orientation="h",
                     labels={"x": "Importance", "y": "Feature"},
                     title="Decision Tree — feature importance")
        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "SVM (RBF) and MLP don't expose native per-feature importances; use "
        "permutation importance or SHAP for those."
    )
