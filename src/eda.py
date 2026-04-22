"""
EDA for the patient-level emergency-risk dataset: descriptive stats,
class balance, feature histograms, and D1-vs-D2 drift.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

from src.feature_engineering import TARGET_COL


def descriptive_stats(df, name="Dataset"):
    print(f"\n{'=' * 60}")
    print(f"Descriptive Statistics — {name}")
    print(f"{'=' * 60}")
    print(f"Shape: {df.shape}")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing):
        print(f"Missing values:\n{missing}")
    return df.describe()


def plot_class_distribution(y, name="Dataset", save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    counts = y.value_counts().sort_index()
    labels = ["Low risk (0)", "High risk (1)"]

    plt.figure(figsize=(6, 4))
    plt.bar([labels[i] for i in counts.index], counts.values,
            color=["#4C78A8", "#E45756"])
    plt.title(f"FREQUENT_ED_USER — {name}")
    plt.ylabel("Patients")
    for i, v in enumerate(counts.values):
        plt.text(i, v, str(v), ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"class_dist_{name}.png"))
    plt.close()


def plot_feature_distributions(df, features, name="Dataset", save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    cols = [c for c in features if c in df.columns]
    if not cols:
        return
    n = len(cols)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows))
    axes = axes.flatten() if n > 1 else [axes]
    for ax, col in zip(axes, cols):
        ax.hist(df[col].dropna(), bins=30, color="#4C78A8", edgecolor="black")
        ax.set_title(col, fontsize=9)
    for ax in axes[n:]:
        ax.set_visible(False)
    plt.suptitle(f"Feature Distributions — {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"feature_dist_{name}.png"))
    plt.close()


def compare_datasets(df1, df2, feature_cols):
    """Mean-shift drift: |mean(D1) - mean(D2)| on shared numeric columns."""
    cols = [c for c in feature_cols if c in df1.columns and c in df2.columns]
    mean1 = df1[cols].mean()
    mean2 = df2[cols].mean()
    drift = pd.DataFrame({
        "D1_mean": mean1,
        "D2_mean": mean2,
        "abs_shift": (mean1 - mean2).abs(),
    })
    return drift.sort_values("abs_shift", ascending=False)


def target_prevalence(df, name="Dataset"):
    """Fraction of high-risk patients."""
    pos = (df[TARGET_COL] == 1).sum()
    n = len(df)
    return {"name": name, "n": n, "positives": int(pos), "rate": float(pos / n) if n else 0.0}
