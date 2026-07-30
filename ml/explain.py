"""
IntelliBank AI - Phase 4 (Explainable AI)
Wraps the trained model with SHAP for global + per-transaction local explanations.
Used both as a standalone script (prints a global summary) and as a module
imported by the backend for real-time local explanations.
"""
import json
import joblib
import numpy as np
import pandas as pd
import shap

ARTIFACT_DIR = "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/ml/artifacts"
DATA_PATH = "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/data/transactions_processed.csv"

with open(f"{ARTIFACT_DIR}/feature_columns.json") as f:
    FEATURE_COLUMNS = json.load(f)
with open(f"{ARTIFACT_DIR}/model_uses_scaler.json") as f:
    USES_SCALER = json.load(f)["uses_scaler"]

_model = joblib.load(f"{ARTIFACT_DIR}/best_model.joblib")
_scaler = joblib.load(f"{ARTIFACT_DIR}/scaler.joblib")

# Human-friendly names for plain-language explanations (analyst-facing)
FEATURE_LABELS = {
    "amount": "Transaction amount",
    "hour_of_day": "Hour of day",
    "day_of_week": "Day of week",
    "is_night": "Late-night timing",
    "amount_zscore_acct": "Amount vs. account's typical spend (z-score)",
    "amount_ratio_acct": "Amount as multiple of account's typical spend",
    "geo_distance_km": "Distance from account's home location",
    "geo_anomaly": "Transaction location far from home (>500km)",
    "velocity_1h": "Number of transactions in the past hour",
    "merchant_risk_flag": "High-risk merchant category",
    "merchant_category_freq": "Merchant category commonness",
}


def _background_sample(n=200):
    df = pd.read_csv(DATA_PATH).sample(n=min(n, 5000), random_state=1)
    return df[FEATURE_COLUMNS]


_explainer = None


def get_explainer():
    global _explainer
    if _explainer is None:
        bg = _background_sample()
        bg_input = _scaler.transform(bg) if USES_SCALER else bg
        if hasattr(_model, "get_booster") or _model.__class__.__name__ in (
            "RandomForestClassifier", "XGBClassifier"
        ):
            _explainer = shap.TreeExplainer(_model)
        else:
            _explainer = shap.LinearExplainer(_model, bg_input)
    return _explainer


def explain_transaction(feature_row: dict, top_k: int = 5):
    """feature_row: dict of {feature_name: value} for ONE transaction."""
    x = pd.DataFrame([feature_row])[FEATURE_COLUMNS]
    x_input = _scaler.transform(x) if USES_SCALER else x

    explainer = get_explainer()
    shap_values = explainer.shap_values(x_input)
    if isinstance(shap_values, list):  # binary classifiers sometimes return [class0, class1]
        shap_values = shap_values[1]
    shap_values = np.array(shap_values).reshape(-1)

    contributions = list(zip(FEATURE_COLUMNS, shap_values, x.iloc[0].tolist()))
    contributions.sort(key=lambda t: abs(t[1]), reverse=True)

    top_features = [
        {
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "value": float(val),
            "shap_contribution": float(shap_val),
            "direction": "increases_risk" if shap_val > 0 else "decreases_risk",
        }
        for feat, shap_val, val in contributions[:top_k]
    ]
    return top_features


def global_summary(sample_size=2000):
    df = _background_sample(sample_size)
    df_input = _scaler.transform(df) if USES_SCALER else df
    explainer = get_explainer()
    shap_values = explainer.shap_values(df_input)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs = np.abs(np.array(shap_values)).mean(axis=0)
    ranking = sorted(zip(FEATURE_COLUMNS, mean_abs), key=lambda t: t[1], reverse=True)
    return [{"feature": f, "label": FEATURE_LABELS.get(f, f), "mean_abs_shap": float(v)}
            for f, v in ranking]


if __name__ == "__main__":
    print("=== Global feature importance (mean |SHAP|) ===")
    for row in global_summary():
        print(f"  {row['label']:45s} {row['mean_abs_shap']:.4f}")

    print("\n=== Example local explanation (one flagged transaction) ===")
    df = pd.read_csv(DATA_PATH)
    fraud_example = df[df["is_fraud"] == 1].iloc[0][FEATURE_COLUMNS].to_dict()
    for row in explain_transaction(fraud_example):
        print(f"  {row['label']:45s} shap={row['shap_contribution']:+.4f}  ({row['direction']})")
