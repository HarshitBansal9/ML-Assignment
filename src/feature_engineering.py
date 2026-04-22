"""
Feature selection and scaling for the patient-level emergency-risk dataset.

Design:
- `split_xy` strips id / leakage columns (PATIENT, FIRST_ENCOUNTER, raw
  EMERGENCY_ENCOUNTERS count) from X.
- `select_features` runs a two-stage filter: a variance-threshold filter
  (drops columns with variance at or below `var_quantile`) followed by an
  absolute Pearson-correlation filter against the target. Fallback returns
  the variance-kept set if correlation is too strict.
- `prepare_splits` glues everything together: split X/y, fit selection on
  train only (to avoid leakage), fit a StandardScaler on train only, and
  transform both train and test.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ID_COLS = ["PATIENT", "FIRST_ENCOUNTER"]
LEAKAGE_COLS = ["EMERGENCY_ENCOUNTERS"]
TARGET_COL = "FREQUENT_ED_USER"


def split_xy(df, target=TARGET_COL):
    """Return (X, y), removing id and leakage columns from X."""
    drop = [c for c in ID_COLS + LEAKAGE_COLS + [target] if c in df.columns]
    y = df[target].astype(int)
    X = df.drop(columns=drop)
    return X, y


def select_features(X_train, y_train, min_abs_corr=0.03, var_quantile=0.0):
    """
    Two-stage filter on numeric columns of X_train:
      1. keep columns with variance strictly above the `var_quantile`-th
         quantile of the variance distribution (default: drop zero-variance).
      2. keep columns whose absolute Pearson correlation with `y_train`
         is at least `min_abs_corr`.

    Returns the ordered list of kept column names. If stage 2 would remove
    everything, returns the stage-1 survivors — we'd rather train on
    weakly-informative features than on nothing.
    """
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        return []

    variances = X_train[num_cols].var()
    cutoff = variances.quantile(var_quantile) if var_quantile > 0 else 0.0
    var_kept = variances[variances > cutoff].index.tolist()
    if not var_kept:
        return []

    corrs = X_train[var_kept].corrwith(y_train.astype(float)).abs().fillna(0.0)
    corr_kept = corrs[corrs >= min_abs_corr].index.tolist()

    return corr_kept if corr_kept else var_kept


def fit_scaler(X_train, cols):
    scaler = StandardScaler()
    scaler.fit(X_train[cols])
    return scaler


def apply_scaler(X, cols, scaler):
    return pd.DataFrame(
        scaler.transform(X[cols]),
        index=X.index,
        columns=cols,
    )


def prepare_splits(train_df, test_df, min_abs_corr=0.03, var_quantile=0.0):
    """
    End-to-end: split X/y on both sides, fit selection + scaler on train only,
    transform both train and test consistently.

    Returns: X_train, X_test, y_train, y_test, kept_cols, scaler
    """
    X_train_raw, y_train = split_xy(train_df)
    X_test_raw, y_test = split_xy(test_df)

    kept = select_features(X_train_raw, y_train,
                           min_abs_corr=min_abs_corr,
                           var_quantile=var_quantile)
    if not kept:
        kept = X_train_raw.select_dtypes(include=[np.number]).columns.tolist()

    scaler = fit_scaler(X_train_raw, kept)
    X_train = apply_scaler(X_train_raw, kept, scaler)
    X_test = apply_scaler(X_test_raw, kept, scaler)
    return X_train, X_test, y_train, y_test, kept, scaler
