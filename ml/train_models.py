"""
IntelliBank AI - Phase 3 (Machine Learning)
Trains Logistic Regression (baseline), Random Forest, and XGBoost.
Handles class imbalance via SMOTE + class weighting, tunes XGBoost with a
small random search, evaluates with Precision/Recall/F1/ROC-AUC/PR-AUC,
and saves the best model + scaler + metrics report.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report,
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

sys_path = "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/data/transactions_processed.csv"
MODEL_DIR = "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/ml/artifacts"

FEATURE_COLUMNS = [
    "amount", "hour_of_day", "day_of_week", "is_night",
    "amount_zscore_acct", "amount_ratio_acct",
    "geo_distance_km", "geo_anomaly",
    "velocity_1h", "merchant_risk_flag", "merchant_category_freq",
]
LABEL_COLUMN = "is_fraud"


def evaluate(name, model, X_test, y_test, scaler=None):
    X_eval = scaler.transform(X_test) if scaler is not None else X_test
    y_prob = model.predict_proba(X_eval)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
    }
    cm = confusion_matrix(y_test, y_pred).tolist()
    print(f"\n=== {name} ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print(f"  confusion_matrix [[TN,FP],[FN,TP]]: {cm}")
    return metrics, cm


def main():
    import os
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_csv(sys_path)
    X = df[FEATURE_COLUMNS]
    y = df[LABEL_COLUMN]

    # stratified train/val/test split (60/20/20), preserving imbalance
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )
    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    # --- SMOTE on training set only ---
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE: {y_train_sm.value_counts().to_dict()}")

    scaler = StandardScaler().fit(X_train_sm)
    X_train_sc = scaler.transform(X_train_sm)

    results = {}

    # 1. Logistic Regression baseline
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
    logreg.fit(X_train_sc, y_train_sm)
    results["logistic_regression"] = evaluate(
        "Logistic Regression (baseline)", logreg, X_test, y_test, scaler
    )[0]

    # 2. Random Forest
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    rf.fit(X_train_sm, y_train_sm)
    results["random_forest"] = evaluate("Random Forest", rf, X_test, y_test)[0]

    # 3. XGBoost with small random search
    scale_pos_weight = (y_train_sm == 0).sum() / max((y_train_sm == 1).sum(), 1)
    xgb_base = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight, random_state=42, n_jobs=-1,
    )
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.9, 1.0],
    }
    search = RandomizedSearchCV(
        xgb_base, param_dist, n_iter=6, scoring="average_precision",
        cv=3, random_state=42, n_jobs=-1,
    )
    search.fit(X_train_sm, y_train_sm)
    best_xgb = search.best_estimator_
    print(f"\nBest XGBoost params: {search.best_params_}")
    results["xgboost"] = evaluate("XGBoost (tuned)", best_xgb, X_test, y_test)[0]

    # --- select best model by PR-AUC (most informative under heavy imbalance) ---
    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    print(f"\n>>> Best model by PR-AUC: {best_name} <<<")

    models = {"logistic_regression": logreg, "random_forest": rf, "xgboost": best_xgb}
    best_model = models[best_name]

    joblib.dump(best_model, f"{MODEL_DIR}/best_model.joblib")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.joblib")
    with open(f"{MODEL_DIR}/feature_columns.json", "w") as f:
        json.dump(FEATURE_COLUMNS, f)
    with open(f"{MODEL_DIR}/metrics_report.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)
    with open(f"{MODEL_DIR}/model_uses_scaler.json", "w") as f:
        json.dump({"uses_scaler": best_name == "logistic_regression"}, f)

    print(f"\nSaved best model ({best_name}) + scaler + metrics to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
