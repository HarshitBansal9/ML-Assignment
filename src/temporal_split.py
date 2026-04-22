"""
Split patient-level rows into Dataset 1 (Historical) and Dataset 2 (Current)
based on a fixed calendar cutoff applied to each patient's first encounter.

We deliberately use a calendar cutoff rather than a cohort-median split:
keeping the cutoff fixed makes Dataset 1/2 interpretable ("before 2015" vs
"2015 onward") and avoids re-drawing the boundary when the cohort changes.
"""
import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_CUTOFF = "2015-01-01"


def temporal_split(df, date_col="FIRST_ENCOUNTER", cutoff_date=DEFAULT_CUTOFF):
    """
    Split `df` (one row per patient) by `date_col` on `cutoff_date`.

    Rows with a missing/unparseable date are dropped — we can't place them
    on either side of the boundary.
    """
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce", utc=True)
    out = out.dropna(subset=[date_col])

    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    dataset1 = out[out[date_col] < cutoff].copy()
    dataset2 = out[out[date_col] >= cutoff].copy()
    return dataset1, dataset2


def create_splits(df, target_col, test_size=0.2, random_state=42, stratify=True):
    """80/20 train/test split, stratified on target by default."""
    y = df[target_col]
    strat = y if stratify and y.nunique() > 1 else None
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=strat,
    )
    return train_df, test_df
