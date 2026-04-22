"""
End-to-end pipeline for the patient-level emergency-risk task.

Steps:
  1. Load raw CSV tables.
  2. Build one-row-per-patient dataframe with the FREQUENT_ED_USER target.
  3. Temporal split: D1 (first encounter < 2015-01-01) vs D2 (>= 2015-01-01).
  4. Train/test split within each period (stratified on the target).
  5. Feature selection (variance + |corr|) + StandardScaler fit on train only.
  6. Hyperparameter-tuned DT/SVM/MLP via GridSearchCV; save + evaluate
     on both D1 test and D2 test (cross-temporal generalisation).
  7. Complexity curves for DT (max_depth) and MLP (hidden sizes).
  8. Continual learning: adapt each model to D2 training data, re-evaluate.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.data_loading import load_csv, build_patient_level_dataset
from src.feature_engineering import prepare_splits, TARGET_COL
from src.temporal_split import temporal_split, create_splits
from src.eda import (
    descriptive_stats, plot_class_distribution, plot_feature_distributions,
    compare_datasets, target_prevalence,
)
from src.models import (
    tuned_models, evaluate_model, save_model, plot_roc_curves,
)
from src.complexity_analysis import dt_complexity_curve, mlp_complexity_curve
from src.continual_learning import (
    continual_learn_mlp, continual_learn_decision_tree, continual_learn_svm,
)


PLOT_DIR = "plots"
MODEL_DIR = "models"


def main():
    print("=" * 60)
    print("Emergency-Risk Pipeline (Patient-Level, Temporal Split)")
    print("=" * 60)

    # 1. Load
    print("\n[1/8] Loading CSV tables...")
    tables = load_csv("csv")
    print(f"  Loaded {len(tables)} tables: {sorted(tables)}")

    # 2. Patient-level feature table
    print("\n[2/8] Building patient-level dataset...")
    patient_df = build_patient_level_dataset(tables)
    print(f"  Patients: {len(patient_df)}  "
          f"FREQUENT_ED_USER rate: {patient_df[TARGET_COL].mean():.3f}")

    # 3. Temporal split (fixed 2015 cutoff on each patient's first encounter)
    print("\n[3/8] Temporal split (cutoff = 2015-01-01)...")
    d1, d2 = temporal_split(patient_df, date_col="FIRST_ENCOUNTER", cutoff_date="2015-01-01")
    for prev in (target_prevalence(d1, "Dataset 1"),
                 target_prevalence(d2, "Dataset 2")):
        print(f"  {prev['name']}: n={prev['n']}, "
              f"positives={prev['positives']} ({prev['rate']:.3f})")

    # 4. Train/test split within each period
    print("\n[4/8] Train/test split within each period...")
    d1_train, d1_test = create_splits(d1, TARGET_COL)
    d2_train, d2_test = create_splits(d2, TARGET_COL)
    print(f"  D1: train={len(d1_train)} test={len(d1_test)}  "
          f"D2: train={len(d2_train)} test={len(d2_test)}")

    # EDA plots
    descriptive_stats(d1, "Dataset 1")
    descriptive_stats(d2, "Dataset 2")
    plot_class_distribution(d1[TARGET_COL], "Dataset1")
    plot_class_distribution(d2[TARGET_COL], "Dataset2")

    # 5. Feature selection + scaling (fit on D1 train only)
    print("\n[5/8] Feature selection + scaling on D1 train...")
    X_train_d1, X_test_d1, y_train_d1, y_test_d1, kept, scaler_d1 = prepare_splits(
        d1_train, d1_test,
    )
    print(f"  Kept {len(kept)} features: {kept}")

    # Reuse the D1-fitted selection/scaler on D2 so cross-evaluation is
    # consistent — X_train_d2/X_test_d2 live in the same feature space.
    from src.feature_engineering import split_xy, apply_scaler
    X_d2_train_raw, y_train_d2 = split_xy(d2_train)
    X_d2_test_raw, y_test_d2 = split_xy(d2_test)
    X_train_d2 = apply_scaler(X_d2_train_raw, kept, scaler_d1)
    X_test_d2 = apply_scaler(X_d2_test_raw, kept, scaler_d1)

    plot_feature_distributions(d1, kept, "Dataset1")
    plot_feature_distributions(d2, kept, "Dataset2")

    drift = compare_datasets(d1, d2, kept)
    print(f"\n  Top drifting features:\n{drift.head(10)}")

    # 6. Hyperparameter-tuned models
    print("\n[6/8] Training tuned models on D1 train (GridSearchCV)...")
    best = tuned_models(X_train_d1, y_train_d1, verbose=1)

    print("\n  Evaluation:")
    for name, model in best.items():
        save_model(model, name)
        m_d1 = evaluate_model(model, X_test_d1, y_test_d1)
        m_d2 = evaluate_model(model, X_test_d2, y_test_d2)
        print(f"  {name:14s}  D1: acc={m_d1['accuracy']:.3f} f1={m_d1['f1']:.3f}   "
              f"D2: acc={m_d2['accuracy']:.3f} f1={m_d2['f1']:.3f}")

    plot_roc_curves(best, X_test_d1, y_test_d1, "Dataset1")
    plot_roc_curves(best, X_test_d2, y_test_d2, "Dataset2")

    # 7. Complexity analysis (bias-variance)
    print("\n[7/8] Complexity analysis...")
    dt_complexity_curve(X_train_d1, y_train_d1, X_test_d1, y_test_d1)
    mlp_complexity_curve(X_train_d1, y_train_d1, X_test_d1, y_test_d1)

    # 8. Continual learning on D2 train
    print("\n[8/8] Continual learning on D2 train...")
    cl = {
        "DecisionTree": continual_learn_decision_tree(best["DecisionTree"], X_train_d2, y_train_d2),
        "SVM": continual_learn_svm(best["SVM"], X_train_d2, y_train_d2),
        "NeuralNetwork": continual_learn_mlp(best["NeuralNetwork"], X_train_d2, y_train_d2),
    }
    for name, model in cl.items():
        save_model(model, f"{name}_continual")
        m = evaluate_model(model, X_test_d2, y_test_d2)
        print(f"  {name:14s} (after CL)  D2: acc={m['accuracy']:.3f} "
              f"prec={m['precision']:.3f} rec={m['recall']:.3f} f1={m['f1']:.3f}")

    print("\n" + "=" * 60)
    print(f"Done. Plots -> {PLOT_DIR}/  models -> {MODEL_DIR}/")
    print("Dashboard: streamlit run src/dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
