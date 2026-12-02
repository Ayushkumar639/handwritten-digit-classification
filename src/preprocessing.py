"""Data loading, inspection, splitting and scaling (leak-free)."""
import os
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def load_data():
    """Load the scikit-learn digits dataset as a DataFrame plus the raw object."""
    digits = load_digits()
    X, y = digits.data, digits.target
    df = pd.DataFrame(X, columns=[f"pixel_{i}" for i in range(X.shape[1])])
    df["label"] = y
    return digits, df


def inspect_data(df, out_dir):
    """Inspect dataset, check missing values and save dataset info."""
    feats = df.drop(columns="label")
    info = {
        "n_samples": int(df.shape[0]),
        "n_features": int(feats.shape[1]),
        "n_classes": int(df["label"].nunique()),
        "missing_values": int(df.isnull().sum().sum()),
        "pixel_min": float(feats.values.min()),
        "pixel_max": float(feats.values.max()),
        "class_counts": {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
    }
    os.makedirs(out_dir, exist_ok=True)
    pd.Series(info).to_json(os.path.join(out_dir, "dataset_info.json"), indent=2)
    return info


def split_and_scale(df, test_size=0.2):
    """80:20 stratified split; the scaler is fitted on the training set ONLY."""
    X = df.drop(columns="label").values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
    scaler = StandardScaler().fit(X_train)       # fit on train only -> no leakage
    return (scaler.transform(X_train), scaler.transform(X_test),
            y_train, y_test, scaler, X_train, X_test)
