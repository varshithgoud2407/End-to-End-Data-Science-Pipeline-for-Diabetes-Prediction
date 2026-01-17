# src/utils.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    _HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None  # type: ignore
    _HAS_XGBOOST = False


# -------------------------
# Config / Dataclasses
# -------------------------
INVALID_ZERO_COLS_DEFAULT = [
    "PlasmaGlucose",
    "DiastolicBloodPressure",
    "TricepsThickness",
    "SerumInsulin",
    "BMI",
]


@dataclass
class SplitData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]


@dataclass
class EvalResult:
    accuracy: float
    roc_auc: float
    confusion_matrix: np.ndarray
    classification_report: str
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray


# -------------------------
# Data loading & cleaning
# -------------------------
def load_data(csv_path: str) -> pd.DataFrame:
    """Load dataset from CSV."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at: {csv_path}")
    return pd.read_csv(csv_path)


def clean_invalid_zeros(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
    strategy: str = "median",
) -> pd.DataFrame:
    """
    Replace medically invalid zeros with NaN in selected columns,
    then impute missing values using strategy ('median' or 'mean').
    """
    df = df.copy()
    cols = cols or INVALID_ZERO_COLS_DEFAULT

    # Replace 0 with NaN
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(0, np.nan)

    # Impute
    if strategy not in {"median", "mean"}:
        raise ValueError("strategy must be 'median' or 'mean'")

    if strategy == "median":
        df[cols] = df[cols].fillna(df[cols].median(numeric_only=True))
    else:
        df[cols] = df[cols].fillna(df[cols].mean(numeric_only=True))

    return df


def split_features_target(
    df: pd.DataFrame,
    target_col: str = "Diabetic",
    drop_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split dataframe into X (features) and y (target).
    Optionally drop columns like PatientID if you prefer.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in dataframe columns.")

    drop_cols = drop_cols or []
    drop_cols = [c for c in drop_cols if c in df.columns and c != target_col]

    X = df.drop([target_col] + drop_cols, axis=1)
    y = df[target_col]

    return X, y


# -------------------------
# Train/test split + scaling
# -------------------------
def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train/test split."""
    strat = y if stratify else None
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )


def scale_split(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit scaler on train and transform train/test.
    Returns scaled arrays + fitted scaler.
    """
    scaler = scaler or StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler


# -------------------------
# Models
# -------------------------
def build_random_forest(
    n_estimators: int = 300,
    random_state: int = 42,
    class_weight: str = "balanced",
) -> RandomForestClassifier:
    """Create a RandomForest model with sensible defaults."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=-1,
    )


def build_xgboost(
    n_estimators: int = 600,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    subsample: float = 0.9,
    colsample_bytree: float = 0.9,
    reg_lambda: float = 1.0,
    random_state: int = 42,
) -> Any:
    """Create an XGBoost model with strong defaults."""
    if not _HAS_XGBOOST:
        raise ImportError("xgboost is not installed. Run: pip install xgboost")

    return XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        random_state=random_state,
        eval_metric="logloss",
        n_jobs=-1,
    )


# -------------------------
# Fit + evaluate
# -------------------------
def fit_model(model: Any, X_train: np.ndarray, y_train: np.ndarray) -> Any:
    """Fit a sklearn-style model and return it."""
    model.fit(X_train, y_train)
    return model


def predict_with_proba(model: Any, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict class labels and probabilities (positive class).
    """
    pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
    else:
        # Fallback for models without predict_proba
        raise ValueError("Model does not support predict_proba, required for ROC-AUC.")
    return pred, proba


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> EvalResult:
    """Return a structured evaluation result for binary classification."""
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred)

    fpr, tpr, thr = roc_curve(y_true, y_proba)

    return EvalResult(
        accuracy=acc,
        roc_auc=auc,
        confusion_matrix=cm,
        classification_report=report,
        fpr=fpr,
        tpr=tpr,
        thresholds=thr,
    )


def cross_validated_roc_auc(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, float]:
    """Compute Stratified K-Fold cross-validated ROC-AUC scores."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    return scores, float(scores.mean())


# -------------------------
# Save / Load artifacts
# -------------------------
def save_artifacts(
    model: Any,
    scaler: StandardScaler,
    model_path: str = "models/xgb_model.pkl",
    scaler_path: str = "models/scaler.pkl",
) -> None:
    """Save model and scaler using joblib."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)


def load_artifacts(
    model_path: str = "models/xgb_model.pkl",
    scaler_path: str = "models/scaler.pkl",
) -> Tuple[Any, StandardScaler]:
    """Load model and scaler from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler
