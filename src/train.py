import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

DATA_PATH = "data/diabetes.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def main():
    df = pd.read_csv(DATA_PATH)

    # Fix medically invalid zeros -> NaN -> impute with median
    cols_zero_invalid = ["PlasmaGlucose", "DiastolicBloodPressure", "TricepsThickness", "SerumInsulin", "BMI"]
    df[cols_zero_invalid] = df[cols_zero_invalid].replace(0, np.nan)
    df[cols_zero_invalid] = df[cols_zero_invalid].fillna(df[cols_zero_invalid].median())

    # Split
    X = df.drop("Diabetic", axis=1)
    y = df["Diabetic"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaling (optional for XGBoost, but OK if already used in your pipeline)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Model
    xgb_model = XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="logloss"
    )

    xgb_model.fit(X_train_s, y_train)

    # Quick holdout ROC-AUC
    proba = xgb_model.predict_proba(X_test_s)[:, 1]
    print("Holdout ROC-AUC:", roc_auc_score(y_test, proba))

    # Cross-validated ROC-AUC (on full data, scaled properly)
    X_s = scaler.fit_transform(X)  # fit on full X for CV scoring only (not for holdout)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(xgb_model, X_s, y, cv=cv, scoring="roc_auc")
    print("CV ROC-AUC:", cv_auc)
    print("Mean CV ROC-AUC:", cv_auc.mean())

    # Save
    joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgb_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print("Saved model + scaler to /models")

if __name__ == "__main__":
    main()
