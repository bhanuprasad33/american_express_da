"""
Data loading module: reads the American Express CSV files into DuckDB.

The raw dataset has one row per customer per month. This module loads the
data into DuckDB tables so that SQL can be used for efficient aggregation.
"""

import os
import duckdb
import pandas as pd


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")


def get_connection(db_path: str = ":memory:"):
    """Return a DuckDB connection."""
    return duckdb.connect(db_path)


def load_train_csv(conn: duckdb.DuckDBPyConnection) -> None:
    """
    Load train.csv into a DuckDB table called 'raw_train'.

    The CSV is large (~50GB full), so we read it in chunks and append.
    If the file is missing, a warning is raised and an empty table is created.
    """
    if not os.path.exists(TRAIN_CSV):
        print(f"[WARN] {TRAIN_CSV} not found. Create an empty raw_train table.")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS raw_train (
                customer_ID VARCHAR,
                S_2 DATE,
                spend_check INTEGER,
                rel_count INTEGER,
                dep_del_30 INTEGER,
                dep_del_60 INTEGER,
                dep_del_90 INTEGER,
                dep_del_120 INTEGER,
                dep_del_150 INTEGER,
                dep_del_180 INTEGER,
                balance_rate DOUBLE,
                due_rate DOUBLE,
                amt_due DOUBLE,
                amt_paid DOUBLE,
                cr_util_rate DOUBLE,
                addr_change_cnt INTEGER,
                go_balance_rate DOUBLE,
                min_del_30 INTEGER,
                max_del_30 INTEGER,
                min_del_60 INTEGER,
                max_del_60 INTEGER,
                min_del_90 INTEGER,
                max_del_90 INTEGER,
                min_del_120 INTEGER,
                max_del_120 INTEGER,
                min_del_150 INTEGER,
                max_del_150 INTEGER,
                min_del_180 INTEGER,
                max_del_180 INTEGER,
                target INTEGER
            )
        """)
        return

    # Read in chunks to handle large files
    chunk_size = 500_000
    first = True
    for chunk in pd.read_csv(TRAIN_CSV, chunksize=chunk_size):
        # Parse date column
        if "S_2" in chunk.columns:
            chunk["S_2"] = pd.to_datetime(chunk["S_2"])
        if first:
            chunk.to_sql("raw_train", conn, index=False, if_exists="replace")
            first = False
        else:
            chunk.to_sql("raw_train", conn, index=False, if_exists="append")
    print(f"[OK] Loaded train data into raw_train table.")


def load_test_csv(conn: duckdb.DuckDBPyConnection) -> None:
    """Load test.csv into a DuckDB table called 'raw_test' (no target)."""
    if not os.path.exists(TEST_CSV):
        print(f"[WARN] {TEST_CSV} not found. Skipping.")
        return

    chunk_size = 500_000
    first = True
    for chunk in pd.read_csv(TEST_CSV, chunksize=chunk_size):
        if "S_2" in chunk.columns:
            chunk["S_2"] = pd.to_datetime(chunk["S_2"])
        if first:
            chunk.to_sql("raw_test", conn, index=False, if_exists="replace")
            first = False
        else:
            chunk.to_sql("raw_test", conn, index=False, if_exists="append")
    print(f"[OK] Loaded test data into raw_test table.")


def get_customer_count(conn: duckdb.DuckDBPyConnection, table: str = "raw_train") -> int:
    """Return the number of unique customers in a table."""
    result = conn.execute(
        f"SELECT COUNT(DISTINCT customer_ID) AS n FROM {table}"
    ).fetchone()
    return result[0]


if __name__ == "__main__":
    conn = get_connection()
    load_train_csv(conn)
    print(f"Unique customers in train: {get_customer_count(conn)}")
    conn.close()
