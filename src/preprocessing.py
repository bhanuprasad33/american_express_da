"""
Preprocessing module: aggregates monthly records to the customer level
using DuckDB SQL, handles missing values, and prepares features for modeling.
"""

import os
import duckdb
import pandas as pd
from data_loader import get_connection, load_train_csv, load_test_csv, DATA_DIR


# Numeric feature columns from the raw dataset
NUMERIC_FEATURES = [
    "spend_check", "rel_count",
    "dep_del_30", "dep_del_60", "dep_del_90", "dep_del_120", "dep_del_150", "dep_del_180",
    "balance_rate", "due_rate", "amt_due", "amt_paid", "cr_util_rate",
    "addr_change_cnt", "go_balance_rate",
    "min_del_30", "max_del_30",
    "min_del_60", "max_del_60",
    "min_del_90", "max_del_90",
    "min_del_120", "max_del_120",
    "min_del_150", "max_del_150",
    "min_del_180", "max_del_180",
]

# Aggregation functions to apply per customer
AGG_FUNCS = ["mean", "std", "min", "max", "last"]


def aggregate_to_customer_level(conn: duckdb.DuckDBPyConnection, table: str = "raw_train") -> pd.DataFrame:
    """
    Aggregate monthly records to one row per customer using SQL.

    For each numeric feature we compute mean, std, min, max, and the last
    (most recent) value. We also compute tenure (months of history) and
    the total number of records per customer.
    """
    feature_exprs = []
    for feat in NUMERIC_FEATURES:
        feature_exprs.append(f'MEAN("{feat}") AS "{feat}_mean"')
        feature_exprs.append(f'STDDEV_SAMP("{feat}") AS "{feat}_std"')
        feature_exprs.append(f'MIN("{feat}") AS "{feat}_min"')
        feature_exprs.append(f'MAX("{feat}") AS "{feat}_max"')
        # Last value ordered by date
        feature_exprs.append(
            f'LAST("{feat}") OVER (PARTITION BY customer_ID ORDER BY "S_2") AS "{feat}_last"'
        )

    # Build the aggregation query
    agg_query = f"""
    WITH monthly_stats AS (
        SELECT
            customer_ID,
            COUNT(*) AS n_months,
            MIN("S_2") AS first_date,
            MAX("S_2") AS last_date,
            {', '.join([f'MEAN("{f}") AS "{f}_mean"' for f in NUMERIC_FEATURES])},
            {', '.join([f'STDDEV_SAMP("{f}") AS "{f}_std"' for f in NUMERIC_FEATURES])},
            {', '.join([f'MIN("{f}") AS "{f}_min"' for f in NUMERIC_FEATURES])},
            {', '.join([f'MAX("{f}") AS "{f}_max"' for f in NUMERIC_FEATURES])}
        FROM {table}
        GROUP BY customer_ID
    ),
    last_values AS (
        SELECT DISTINCT ON (customer_ID)
            customer_ID,
            {', '.join([f'"{f}" AS "{f}_last"' for f in NUMERIC_FEATURES])}
        FROM {table}
        ORDER BY customer_ID, "S_2" DESC
    )
    SELECT
        m.customer_ID,
        m.n_months,
        EXTRACT(YEAR FROM AGE(m.last_date, m.first_date)) * 12 +
        EXTRACT(MONTH FROM AGE(m.last_date, m.first_date)) AS tenure_months,
        {', '.join([f'm."{f}_mean" AS "{f}_mean"' for f in NUMERIC_FEATURES])},
        {', '.join([f'm."{f}_std" AS "{f}_std"' for f in NUMERIC_FEATURES])},
        {', '.join([f'm."{f}_min" AS "{f}_min"' for f in NUMERIC_FEATURES])},
        {', '.join([f'm."{f}_max" AS "{f}_max"' for f in NUMERIC_FEATURES])},
        {', '.join([f'l."{f}_last" AS "{f}_last"' for f in NUMERIC_FEATURES])}
    FROM monthly_stats m
    JOIN last_values l ON m.customer_ID = l.customer_ID
    """

    if "target" in conn.execute(f"SELECT * FROM {table} LIMIT 1").description:
        agg_query = agg_query.replace(
            "FROM monthly_stats m",
            f'FROM monthly_stats m JOIN (SELECT customer_ID, MAX(target) AS target FROM {table} GROUP BY customer_ID) t ON m.customer_ID = t.customer_ID'
        )

    df = conn.execute(agg_query).fetchdf()
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values with the median for each column.
    Also add binary flags indicating whether a value was missing.
    """
    numeric_cols = df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[f"{col}_missing"] = df[col].isna().astype(int)
            df[col] = df[col].fillna(median_val)
    return df


def prepare_features(df: pd.DataFrame, target_col: str = "target") -> tuple:
    """
    Split the dataframe into features (X) and target (y).
    Exclude customer_ID and target from features.
    """
    exclude_cols = [c for c in df.columns if c in ("customer_ID", "target")]
    X = df.drop(columns=exclude_cols)
    y = df["target"] if "target" in df.columns else None
    return X, y


def run_preprocessing(output_dir: str = None) -> dict:
    """
    Main entry point: load data, aggregate, handle missing values, save results.
    Returns a dict with paths to saved artifacts.
    """
    if output_dir is None:
        output_dir = DATA_DIR

    os.makedirs(output_dir, exist_ok=True)
    conn = get_connection()

    print("Loading train data...")
    load_train_csv(conn)

    print("Aggregating to customer level...")
    df_train = aggregate_to_customer_level(conn, "raw_train")
    print(f"  -> {df_train.shape[0]} customers, {df_train.shape[1]} columns")

    print("Handling missing values...")
    df_train = handle_missing_values(df_train)

    # Save preprocessed data
    train_path = os.path.join(output_dir, "train_customers.parquet")
    df_train.to_parquet(train_path, index=False)
    print(f"  -> Saved to {train_path}")

    # Split by customer for modeling
    from sklearn.model_selection import train_test_split
    customer_ids = df_train["customer_ID"].values
    _, _, idx_train, idx_test = train_test_split(
        range(len(customer_ids)), test_size=0.30, random_state=42
    )
    idx_train, idx_val = train_test_split(
        idx_train, test_size=0.20, random_state=42  # 0.20 * 0.70 = 0.14 ~ 15%
    )

    splits = {
        "train": df_train.iloc[idx_train],
        "val": df_train.iloc[idx_val],
        "test": df_train.iloc[idx_test],
    }
    for split_name, split_df in splits.items():
        path = os.path.join(output_dir, f"train_{split_name}_customers.parquet")
        split_df.to_parquet(path, index=False)
        print(f"  -> {split_name}: {len(split_df)} customers saved to {path}")

    conn.close()
    return {"train_path": train_path, "splits": splits}


if __name__ == "__main__":
    run_preprocessing()
