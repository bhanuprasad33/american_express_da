"""
Exploratory Data Analysis module.

Answers: Which customer groups had higher historical default rates?

Segments customers by tenure, payment behavior, and credit utilization,
then compares default rates across groups.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import DATA_DIR


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")


def load_preprocessed_data(data_dir: str = None) -> pd.DataFrame:
    """Load the preprocessed customer-level train data."""
    if data_dir is None:
        data_dir = DATA_DIR
    path = os.path.join(data_dir, "train_customers.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Preprocessed data not found at {path}. Run preprocessing.py first."
        )
    return pd.read_parquet(path)


def default_rate_by_tenure(df: pd.DataFrame, n_bins: int = 6) -> pd.DataFrame:
    """
    Segment customers by tenure (months of account history) and compute
    default rate for each group.
    """
    df = df.copy()
    df["tenure_bin"] = pd.cut(
        df["tenure_months"], bins=n_bins, labels=False
    )
    grouped = df.groupby("tenure_bin").agg(
        n_customers=("customer_ID", "count"),
        n_defaulters=("target", "sum"),
        default_rate=("target", "mean")
    ).reset_index()
    grouped["tenure_range"] = [
        f"{int(df['tenure_months'].quantile(i/n_bins))}-{int(df['tenure_months'].quantile((i+1)/n_bins))} mo"
        for i in range(n_bins)
    ]
    return grouped


def default_rate_by_delinquency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Segment customers by their maximum delinquency count (dep_del_30 max)
    and compute default rate for each group.
    """
    df = df.copy()
    # Bin the max delinquency count
    df["delinquency_level"] = pd.cut(
        df["dep_del_30_max"],
        bins=[-1, 0, 1, 2, 3, 100],
        labels=["0 (clean)", "1", "2", "3", "4+"]
    )
    grouped = df.groupby("delinquency_level", observed=True).agg(
        n_customers=("customer_ID", "count"),
        n_defaulters=("target", "sum"),
        default_rate=("target", "mean")
    ).reset_index()
    return grouped


def default_rate_by_credit_utilization(df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """
    Segment customers by credit utilization rate (cr_util_rate mean)
    and compute default rate for each group.
    """
    df = df.copy()
    df["util_bin"] = pd.qcut(
        df["cr_util_rate_mean"], q=n_bins, labels=False, duplicates="drop"
    )
    grouped = df.groupby("util_bin").agg(
        n_customers=("customer_ID", "count"),
        n_defaulters=("target", "sum"),
        default_rate=("target", "mean")
    ).reset_index()
    grouped["util_range"] = [
        f"{df['cr_util_rate_mean'].quantile((i+0.5)/n_bins):.1%}"
        for i in range(len(grouped))
    ]
    return grouped


def plot_default_rate_by_tenure(df: pd.DataFrame, output_path: str = None) -> None:
    """Plot default rate vs. customer tenure."""
    grouped = default_rate_by_tenure(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(grouped["tenure_range"], grouped["default_rate"] * 100, color="#2E86AB")
    ax.set_ylabel("Default Rate (%)")
    ax.set_title("Default Rate by Customer Tenure")
    ax.set_xlabel("Tenure (months)")
    ax.tick_params(axis="x", rotation=45)
    for bar, rate in zip(bars, grouped["default_rate"] * 100):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{rate:.1f}%", ha="center", va="bottom", fontsize=9
        )
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  -> Saved tenure plot to {output_path}")
    plt.close(fig)


def plot_default_rate_by_delinquency(df: pd.DataFrame, output_path: str = None) -> None:
    """Plot default rate vs. delinquency level."""
    grouped = default_rate_by_delinquency(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(grouped["delinquency_level"], grouped["default_rate"] * 100, color="#E94F37")
    ax.set_ylabel("Default Rate (%)")
    ax.set_title("Default Rate by Delinquency Level (30+ days)")
    ax.set_xlabel("Max 30+ Day Delinquency Count")
    for bar, rate in zip(bars, grouped["default_rate"] * 100):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{rate:.1f}%", ha="center", va="bottom", fontsize=9
        )
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  -> Saved delinquency plot to {output_path}")
    plt.close(fig)


def plot_default_rate_by_utilization(df: pd.DataFrame, output_path: str = None) -> None:
    """Plot default rate vs. credit utilization."""
    grouped = default_rate_by_credit_utilization(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(grouped["util_range"], grouped["default_rate"] * 100, color="#2A9D8F")
    ax.set_ylabel("Default Rate (%)")
    ax.set_title("Default Rate by Credit Utilization Level")
    ax.set_xlabel("Average Credit Utilization")
    for bar, rate in zip(bars, grouped["default_rate"] * 100):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{rate:.1f}%", ha="center", va="bottom", fontsize=9
        )
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  -> Saved utilization plot to {output_path}")
    plt.close(fig)


def feature_correlation_heatmap(df: pd.DataFrame, top_n: int = 15, output_path: str = None) -> None:
    """Plot correlation heatmap of top correlated features with target."""
    corr = df.corr(numeric_only=True)
    target_corr = corr["target"].abs().sort_values(ascending=False).head(top_n + 1)
    top_features = target_corr.index.tolist()
    top_corr = corr.loc[top_features, top_features]

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(top_corr, annot=True, fmt=".2f", cmap="RdYlBu_r", center=0,
                ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(f"Correlation Heatmap (Top {top_n} Features)")
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  -> Saved correlation heatmap to {output_path}")
    plt.close(fig)


def run_eda(data_dir: str = None, output_dir: str = None) -> dict:
    """
    Run the full EDA pipeline and save all outputs.
    Returns a summary dict.
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    print("Loading preprocessed data...")
    df = load_preprocessed_data(data_dir)
    print(f"  -> {df.shape[0]} customers, {df.shape[1]} columns")

    overall_rate = df["target"].mean()
    print(f"  -> Overall default rate: {overall_rate:.2%}")

    findings = {}

    # Tenure analysis
    print("\n[1/4] Analyzing default rate by tenure...")
    tenure_df = default_rate_by_tenure(df)
    findings["tenure"] = tenure_df.to_dict(orient="records")
    plot_default_rate_by_tenure(df, os.path.join(output_dir, "default_rate_by_tenure.png"))

    # Delinquency analysis
    print("[2/4] Analyzing default rate by delinquency level...")
    delinq_df = default_rate_by_delinquency(df)
    findings["delinquency"] = delinq_df.to_dict(orient="records")
    plot_default_rate_by_delinquency(df, os.path.join(output_dir, "default_rate_by_delinquency.png"))

    # Utilization analysis
    print("[3/4] Analyzing default rate by credit utilization...")
    util_df = default_rate_by_credit_utilization(df)
    findings["utilization"] = util_df.to_dict(orient="records")
    plot_default_rate_by_utilization(df, os.path.join(output_dir, "default_rate_by_utilization.png"))

    # Correlation heatmap
    print("[4/4] Generating feature correlation heatmap...")
    feature_correlation_heatmap(df, output_path=os.path.join(output_dir, "feature_correlation.png"))

    summary = {
        "n_customers": len(df),
        "overall_default_rate": overall_rate,
        "n_features": df.shape[1] - 2,  # exclude customer_ID and target
        "output_dir": output_dir,
    }
    print(f"\nEDA complete. Summary: {summary}")
    return summary


if __name__ == "__main__":
    run_eda()
