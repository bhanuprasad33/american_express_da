"""
Streamlit dashboard for the American Express Default Risk Analysis project.

Shows:
- Overall default rate and dataset summary
- Default rates by customer segment (tenure, delinquency, utilization)
- Model performance comparison (Logistic Regression vs. LightGBM)
- Feature importance
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")


st.set_page_config(
    page_title="Amex Default Risk Analysis",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Credit Card Default Risk Analysis & Prediction")
st.markdown(
    """
    Interactive dashboard for the **American Express Default Prediction** project.
    This analysis answers two questions:
    1. **Which customer groups had higher historical default rates?**
    2. **How well can a model predict default for customers it has never seen?**
    """
)

# ---------------------------------------------------------------------------
# Sidebar: data status
# ---------------------------------------------------------------------------
st.sidebar.header("📁 Data Status")

train_path = os.path.join(DATA_DIR, "train_customers.parquet")
if os.path.exists(train_path):
    df = pd.read_parquet(train_path)
    st.sidebar.success(f"✅ Loaded {len(df):,} customers")
    st.sidebar.metric("Features", df.shape[1] - 2)
    overall_rate = df["target"].mean()
    st.sidebar.metric("Overall Default Rate", f"{overall_rate:.2%}")
    data_loaded = True
else:
    st.sidebar.warning("⚠️ Preprocessed data not found.")
    st.sidebar.info(
        "Run `python -m src.preprocessing` first to generate the customer-level dataset."
    )
    data_loaded = False

# ---------------------------------------------------------------------------
# Tab 1: Dataset Overview
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Dataset Overview",
    "👥 Customer Segments",
    "🤖 Model Performance",
    "🔑 Feature Importance",
])

with tab1:
    st.header("Dataset Overview")
    if data_loaded:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Customers", f"{len(df):,}")
        col2.metric("Defaulters", f"{int(df['target'].sum()):,}")
        col3.metric("Default Rate", f"{overall_rate:.2%}")

        st.subheader("Sample Data")
        st.dataframe(df.head(20), use_container_width=True)

        st.subheader("Feature Summary")
        desc = df.drop(columns=["customer_ID", "target"]).describe().T
        st.dataframe(desc[["mean", "std", "min", "50%", "max"]], use_container_width=True)

    else:
        st.info("Run preprocessing to see dataset overview.")

# ---------------------------------------------------------------------------
# Tab 2: Customer Segments
# ---------------------------------------------------------------------------
with tab2:
    st.header("Default Rates by Customer Segment")
    if data_loaded:
        # Tenure
        st.subheader("📅 Default Rate by Customer Tenure")
        n_bins = 6
        tenure_cut = pd.cut(df["tenure_months"], bins=n_bins, labels=False)
        tenure_groups = df.groupby(tenure_cut).agg(
            n_customers=("customer_ID", "count"),
            default_rate=("target", "mean")
        ).reset_index()
        tenure_groups["tenure_range"] = [
            f"{int(df['tenure_months'].quantile(i/n_bins))}-{int(df['tenure_months'].quantile((i+1)/n_bins))} mo"
            for i in range(n_bins)
        ]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(tenure_groups["tenure_range"], tenure_groups["default_rate"] * 100, color="#2E86AB")
        ax.set_ylabel("Default Rate (%)")
        ax.set_title("Default Rate by Customer Tenure")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)
        plt.close(fig)

        # Delinquency
        st.subheader("⚠️ Default Rate by Delinquency Level")
        df_tmp = df.copy()
        df_tmp["delq_level"] = pd.cut(
            df_tmp["dep_del_30_max"],
            bins=[-1, 0, 1, 2, 3, 100],
            labels=["0 (clean)", "1", "2", "3", "4+"]
        )
        delq_groups = df_tmp.groupby("delq_level", observed=True).agg(
            n_customers=("customer_ID", "count"),
            default_rate=("target", "mean")
        ).reset_index()
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(delq_groups["delq_level"], delq_groups["default_rate"] * 100, color="#E94F37")
        ax.set_ylabel("Default Rate (%)")
        ax.set_title("Default Rate by Delinquency Level (30+ days)")
        st.pyplot(fig)
        plt.close(fig)

        # Utilization
        st.subheader("💳 Default Rate by Credit Utilization")
        df_tmp2 = df.copy()
        df_tmp2["util_bin"] = pd.qcut(
            df_tmp2["cr_util_rate_mean"], q=5, labels=False, duplicates="drop"
        )
        util_groups = df_tmp2.groupby("util_bin").agg(
            n_customers=("customer_ID", "count"),
            default_rate=("target", "mean")
        ).reset_index()
        util_groups["util_range"] = [
            f"{df_tmp2['cr_util_rate_mean'].quantile((i+0.5)/5):.1%}"
            for i in range(len(util_groups))
        ]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(util_groups["util_range"], util_groups["default_rate"] * 100, color="#2A9D8F")
        ax.set_ylabel("Default Rate (%)")
        ax.set_title("Default Rate by Credit Utilization Level")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Run preprocessing to see customer segment analysis.")

# ---------------------------------------------------------------------------
# Tab 3: Model Performance
# ---------------------------------------------------------------------------
with tab3:
    st.header("Model Performance Comparison")

    lr_path = os.path.join(MODEL_DIR, "logistic_regression_results.json")
    lgbm_path = os.path.join(MODEL_DIR, "lightgbm_results.json")

    if os.path.exists(lr_path) and os.path.exists(lgbm_path):
        import json
        with open(lr_path) as f:
            lr_results = json.load(f)
        with open(lgbm_path) as f:
            lgbm_results = json.load(f)

        # Comparison table
        st.subheader("Test Set Metrics")
        comp_df = pd.DataFrame({
            "Model": ["Logistic Regression", "LightGBM"],
            "ROC-AUC": [
                lr_results["test"]["roc_auc"],
                lgbm_results["test"]["roc_auc"],
            ],
            "Average Precision": [
                lr_results["test"]["avg_precision"],
                lgbm_results["test"]["avg_precision"],
            ],
        })
        st.dataframe(comp_df, use_container_width=True)

        # Bar chart comparison
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        models = ["Logistic Regression", "LightGBM"]
        roc_vals = [lr_results["test"]["roc_auc"], lgbm_results["test"]["roc_auc"]]
        ap_vals = [lr_results["test"]["avg_precision"], lgbm_results["test"]["avg_precision"]]

        axes[0].bar(models, roc_vals, color=["#2E86AB", "#E94F37"])
        axes[0].set_ylabel("ROC-AUC")
        axes[0].set_title("ROC-AUC Comparison")
        axes[0].set_ylim(0, 1)
        for i, v in enumerate(roc_vals):
            axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center")

        axes[1].bar(models, ap_vals, color=["#2E86AB", "#E94F37"])
        axes[1].set_ylabel("Average Precision")
        axes[1].set_title("Average Precision Comparison")
        axes[1].set_ylim(0, 1)
        for i, v in enumerate(ap_vals):
            axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Per-split metrics
        st.subheader("Metrics by Split")
        splits = ["train", "val", "test"]
        split_df = []
        for split in splits:
            split_df.append({
                "Split": split.capitalize(),
                "LR ROC-AUC": lr_results[split]["roc_auc"],
                "LR AP": lr_results[split]["avg_precision"],
                "LGBM ROC-AUC": lgbm_results[split]["roc_auc"],
                "LGBM AP": lgbm_results[split]["avg_precision"],
            })
        st.dataframe(pd.DataFrame(split_df), use_container_width=True)
    else:
        st.info(
            "Run `python -m src.models` to train models and see performance metrics."
        )

# ---------------------------------------------------------------------------
# Tab 4: Feature Importance
# ---------------------------------------------------------------------------
with tab4:
    st.header("Feature Importance (LightGBM)")
    fi_path = os.path.join(MODEL_DIR, "feature_importance.csv")
    if os.path.exists(fi_path):
        fi = pd.read_csv(fi_path)
        fig, ax = plt.subplots(figsize=(10, 8))
        fi_sorted = fi.sort_values("importance", ascending=True)
        ax.barh(fi_sorted["feature"], fi_sorted["importance"], color="#6A4C93")
        ax.set_xlabel("Importance (Gain)")
        ax.set_title("Top 20 Feature Importances")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Feature Table")
        st.dataframe(fi, use_container_width=True)
    else:
        st.info("Run `python -m src.models` to generate feature importance.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
    <p>Amex Default Risk Analysis &middot; Built with Python, DuckDB, scikit-learn, LightGBM, and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True,
)
