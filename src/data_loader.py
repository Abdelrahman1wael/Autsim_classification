"""Data loading and train-only scaling utilities for Chapter 5 AI models."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_train_test_data(data_dir: str = "data", use_smote_train: bool = True):
    """
    Load engineered train and untouched test datasets.
    Fits StandardScaler strictly on the training set.
    """
    base = Path(data_dir)
    train_file = base / ("ch5_train_smote.csv" if use_smote_train else "ch5_train_fe.csv")
    test_file = base / "ch5_test_fe.csv"

    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"Expected {train_file} and {test_file}. Run Notebooks 02-04 first."
        )

    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)

    drop_cols = {"target", "boosting_score"}
    feature_names = [c for c in train_df.columns if c not in drop_cols]
    X_train = train_df[feature_names].values
    y_train = train_df["target"].values.astype(int)
    X_test = test_df[feature_names].values
    y_test = test_df["target"].values.astype(int)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    return {
        "X_train_sc": X_train_sc,
        "y_train": y_train,
        "X_test_sc": X_test_sc,
        "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler,
    }

