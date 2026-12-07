"""
Model training module.

Trains two models on customer-level aggregated features:
1. Logistic Regression (linear baseline)
2. LightGBM (gradient-boosted trees)

The data is split by customer so each customer appears in only one split.
Models are evaluated using ROC-AUC and Average Precision.
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
import lightgbm as lgb
from data_loader import DATA_DIR


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")


def load_split(data_dir: str, split: str) -> tuple:
    """Load a preprocessed split and return (X, y, customer_ids)."""
    path = os.path.join(data_dir, f"train_{split}_customers.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Split data not found at {path}. Run preprocessing.py first."
        )
    df = pd.read_parquet(path)
    y = df["target"].values
    customer_ids = df["customer_ID"].values
    exclude = ["customer_ID", "target"]
    X = df.drop(columns=[c for c in df.columns if c in exclude])
    return X, y, customer_ids


def get_feature_columns(data_dir: str, split: str = "train") -> list:
    """Get the list of feature column names from a split."""
    X, _, _ = load_split(data_dir, split)
    return list(X.columns)


def train_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Train a logistic regression model with standardized features.
    Returns the fitted model, scaler, and evaluation metrics.
    """
    print("\n=== Training Logistic Regression ===")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        C=0.1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_s, y_train)

    # Evaluate
    results = {}
    for name, X in [("train", X_train_s), ("val", X_val_s), ("test", X_test_s)]:
        y_pred = y_true = None
        if name == "train":
            y_true = y_train
        elif name == "val":
            y_true = y_val
        else:
            y_true = y_test
        y_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        results[name] = {
            "roc_auc": roc_auc_score(y_true, y_proba),
            "avg_precision": average_precision_score(y_true, y_proba),
        }
        print(f"  {name}: ROC-AUC = {results[name]['roc_auc']:.4f}, "
              f"AP = {results[name]['avg_precision']:.4f}")

    return model, scaler, results


def train_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols):
    """
    Train a LightGBM gradient-boosted tree model with early stopping.
    Returns the fitted model and evaluation metrics.
    """
    print("\n=== Training LightGBM ===")
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
    val_data = lgb.Dataset(X_val, label=y_val, feature_name=feature_cols, reference=train_data)

    params = {
        "objective": "binary",
        "metric": ["auc", "average_precision"],
        "boosting_type": "gbdt",
        "num_leaves": 63,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "scale_pos_weight": (y_train == 0).sum() / (y_train == 1).sum(),
        "verbose": -1,
        "seed": 42,
    }

    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=True),
                   lgb.log_evaluation(100)],
    )

    # Evaluate
    results = {}
    for name, X, y_true in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        y_proba = model.predict(X, num_iteration=model.best_iteration)
        y_pred = (y_proba >= 0.5).astype(int)
        results[name] = {
            "roc_auc": roc_auc_score(y_true, y_proba),
            "avg_precision": average_precision_score(y_true, y_proba),
        }
        print(f"  {name}: ROC-AUC = {results[name]['roc_auc']:.4f}, "
              f"AP = {results[name]['avg_precision']:.4f}")

    return model, results


def get_feature_importance(model, feature_cols: list, top_n: int = 20) -> pd.DataFrame:
    """Extract feature importances from a LightGBM model."""
    importance = model.feature_importance(importance_type="gain")
    fi = pd.DataFrame({
        "feature": feature_cols,
        "importance": importance,
    }).sort_values("importance", ascending=False).head(top_n)
    return fi


def save_results(results: dict, model_name: str, output_dir: str = None) -> None:
    """Save model evaluation results to JSON."""
    if output_dir is None:
        output_dir = MODEL_DIR
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{model_name}_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  -> Saved results to {path}")


def run_training(data_dir: str = None, output_dir: str = None) -> dict:
    """
    Main entry point: load splits, train both models, evaluate, save results.
    Returns a dict with model paths and metrics.
    """
    if data_dir is None:
        data_dir = DATA_DIR
    if output_dir is None:
        output_dir = MODEL_DIR
    os.makedirs(output_dir, exist_ok=True)

    print("Loading data splits...")
    feature_cols = get_feature_columns(data_dir, "train")
    X_train, y_train, _ = load_split(data_dir, "train")
    X_val, y_val, _ = load_split(data_dir, "val")
    X_test, y_test, _ = load_split(data_dir, "test")
    print(f"  -> Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    print(f"  -> Features: {X_train.shape[1]}")

    # Train Logistic Regression
    lr_model, scaler, lr_results = train_logistic_regression(
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    save_results(lr_results, "logistic_regression", output_dir)

    # Save LR model
    lr_path = os.path.join(output_dir, "logistic_regression.pkl")
    with open(lr_path, "wb") as f:
        pickle.dump({"model": lr_model, "scaler": scaler, "feature_cols": feature_cols}, f)
    print(f"  -> Saved LR model to {lr_path}")

    # Train LightGBM
    lgbm_model, lgbm_results = train_lightgbm(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_cols
    )
    save_results(lgbm_results, "lightgbm", output_dir)

    # Save LGBM model
    lgbm_path = os.path.join(output_dir, "lightgbm.txt")
    lgbm_model.save_model(lgbm_path)
    print(f"  -> Saved LGBM model to {lgbm_path}")

    # Feature importance
    fi = get_feature_importance(lgbm_model, feature_cols)
    fi_path = os.path.join(output_dir, "feature_importance.csv")
    fi.to_csv(fi_path, index=False)
    print(f"  -> Saved feature importance to {fi_path}")

    summary = {
        "logistic_regression": lr_results,
        "lightgbm": lgbm_results,
        "best_model": "lightgbm" if lgbm_results["test"]["roc_auc"] > lr_results["test"]["roc_auc"] else "logistic_regression",
        "feature_importance_path": fi_path,
    }
    print(f"\nTraining complete. Best model: {summary['best_model']}")
    return summary


if __name__ == "__main__":
    run_training()
