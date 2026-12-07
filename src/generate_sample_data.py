"""
Generate a small synthetic sample of the American Express dataset for
demonstration and testing purposes.

This creates a realistic-looking dataset with the same schema as the
competition data, allowing you to run the full pipeline without downloading
the ~50GB official dataset.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Ensure the project root is on the path for imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def generate_sample_train(n_customers: int = 500, n_months: int = 6, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic train.csv-like dataframe."""
    np.random.seed(seed)

    rows = []
    base_date = datetime(2023, 1, 1)

    for cust_id in range(n_customers):
        # Customer-level attributes
        tenure = np.random.randint(1, 36)  # months since account opening
        is_defaulter = np.random.binomial(1, 0.07)  # ~7% default rate

        # Payment behavior correlated with default
        if is_defaulter:
            base_delq = np.random.randint(1, 4)
            base_util = np.random.uniform(0.5, 1.0)
            base_spend = np.random.uniform(500, 3000)
        else:
            base_delq = np.random.randint(0, 2)
            base_util = np.random.uniform(0.1, 0.6)
            base_spend = np.random.uniform(200, 5000)

        for m in range(n_months):
            s2 = base_date + timedelta(days=30 * m)
            delq_30 = np.random.binomial(1, 0.1 + 0.15 * base_delq)
            delq_60 = np.random.binomial(1, 0.05 * delq_30)
            delq_90 = np.random.binomial(1, 0.03 * delq_60)
            delq_120 = np.random.binomial(1, 0.02 * delq_90)
            delq_150 = np.random.binomial(1, 0.01 * delq_120)
            delq_180 = np.random.binomial(1, 0.01 * delq_150)

            rows.append({
                "customer_ID": f"b{1000000000 + cust_id:010d}",
                "S_2": s2.strftime("%Y-%m-%d"),
                "spend_check": np.random.choice([0, 1], p=[0.1, 0.9]),
                "rel_count": np.random.randint(1, 10),
                "dep_del_30": delq_30,
                "dep_del_60": delq_60,
                "dep_del_90": delq_90,
                "dep_del_120": delq_120,
                "dep_del_150": delq_150,
                "dep_del_180": delq_180,
                "balance_rate": np.random.uniform(0, 1),
                "due_rate": np.random.uniform(0, 1),
                "amt_due": np.random.uniform(100, 10000),
                "amt_paid": np.random.uniform(50, 8000),
                "cr_util_rate": base_util + np.random.normal(0, 0.1),
                "addr_change_cnt": np.random.randint(0, 3),
                "go_balance_rate": np.random.uniform(0, 1),
                "min_del_30": delq_30,
                "max_del_30": delq_30,
                "min_del_60": delq_60,
                "max_del_60": delq_60,
                "min_del_90": delq_90,
                "max_del_90": delq_90,
                "min_del_120": delq_120,
                "max_del_120": delq_120,
                "min_del_150": delq_150,
                "max_del_150": delq_150,
                "min_del_180": delq_180,
                "max_del_180": delq_180,
                "target": is_defaulter,
            })

    df = pd.DataFrame(rows)
    df["cr_util_rate"] = df["cr_util_rate"].clip(0, 1)
    return df


def main():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)

    print("Generating synthetic train.csv...")
    df_train = generate_sample_train(n_customers=500, n_months=6)
    train_path = os.path.join(data_dir, "train.csv")
    df_train.to_csv(train_path, index=False)
    print(f"  -> Saved {len(df_train)} rows to {train_path}")
    print(f"  -> Unique customers: {df_train['customer_ID'].nunique()}")
    print(f"  -> Default rate: {df_train['target'].mean():.2%}")

    # Also generate preprocessed customer-level data directly
    print("\nGenerating preprocessed customer-level data...")
    from src.preprocessing import aggregate_to_customer_level, handle_missing_values
    import duckdb

    conn = duckdb.connect(":memory:")
    df_train.to_sql("raw_train", conn, index=False, if_exists="replace")

    df_customers = aggregate_to_customer_level(conn, "raw_train")
    df_customers = handle_missing_values(df_customers)

    cust_path = os.path.join(data_dir, "train_customers.parquet")
    df_customers.to_parquet(cust_path, index=False)
    print(f"  -> Saved {len(df_customers)} customers to {cust_path}")

    # Generate splits
    from sklearn.model_selection import train_test_split
    customer_ids = df_customers["customer_ID"].values
    _, _, idx_train, idx_test = train_test_split(
        range(len(customer_ids)), test_size=0.30, random_state=42
    )
    idx_train, idx_val = train_test_split(
        idx_train, test_size=0.20, random_state=42
    )
    splits = {"train": idx_train, "val": idx_val, "test": idx_test}
    for split_name, idx in splits.items():
        split_df = df_customers.iloc[idx]
        path = os.path.join(data_dir, f"train_{split_name}_customers.parquet")
        split_df.to_parquet(path, index=False)
        print(f"  -> {split_name}: {len(split_df)} customers")

    conn.close()
    print("\nSample data generation complete!")


if __name__ == "__main__":
    main()
