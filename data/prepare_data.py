"""
IntelliBank AI - Phase 2 (Data): cleaning, EDA summary, feature engineering.
Produces data/transactions_processed.csv used by ml/train_models.py
"""
import numpy as np
import pandas as pd

RAW_PATH = "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/data/transactions_raw.csv"
OUT_PATH = "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/data/transactions_processed.csv"


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset="transaction_id").copy()
    dupes_removed = before - len(df)

    missing_before = df["merchant_category"].isna().sum()
    df["merchant_category"] = df["merchant_category"].fillna("unknown")

    df["amount"] = df["amount"].clip(lower=0.01)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    print(f"[clean] removed {dupes_removed} duplicate rows")
    print(f"[clean] filled {missing_before} missing merchant_category values with 'unknown'")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_night"] = df["hour_of_day"].isin([0, 1, 2, 3, 4, 23]).astype(int)

    df["amount_zscore_acct"] = (
        (df["amount"] - df["avg_txn_amount"]) / df["avg_txn_amount"].replace(0, 1)
    )
    df["amount_ratio_acct"] = df["amount"] / df["avg_txn_amount"].replace(0, 1)

    df["geo_distance_km"] = haversine_km(
        df["home_lat"], df["home_lon"], df["txn_lat"], df["txn_lon"]
    )
    df["geo_anomaly"] = (df["geo_distance_km"] > 500).astype(int)

    high_risk = {"jewelry", "gambling", "crypto_exchange", "electronics"}
    df["merchant_risk_flag"] = df["merchant_category"].isin(high_risk).astype(int)

    # frequency encoding for merchant category
    freq = df["merchant_category"].value_counts(normalize=True)
    df["merchant_category_freq"] = df["merchant_category"].map(freq)

    return df


FEATURE_COLUMNS = [
    "amount", "hour_of_day", "day_of_week", "is_night",
    "amount_zscore_acct", "amount_ratio_acct",
    "geo_distance_km", "geo_anomaly",
    "velocity_1h", "merchant_risk_flag", "merchant_category_freq",
]
LABEL_COLUMN = "is_fraud"
ID_COLUMNS = ["transaction_id", "account_id", "timestamp"]


def run_eda(df: pd.DataFrame):
    print("\n--- EDA summary ---")
    print(f"Rows: {len(df)}  Fraud rate: {df[LABEL_COLUMN].mean()*100:.3f}%")
    print("Amount by class (mean):")
    print(df.groupby(LABEL_COLUMN)["amount"].mean())
    print("Night-time txn rate by class:")
    print(df.groupby(LABEL_COLUMN)["is_night"].mean())
    print("Correlation of engineered features with label:")
    corrs = df[FEATURE_COLUMNS + [LABEL_COLUMN]].corr()[LABEL_COLUMN].drop(LABEL_COLUMN)
    print(corrs.sort_values(ascending=False))


if __name__ == "__main__":
    raw = pd.read_csv(RAW_PATH)
    cleaned = clean(raw)
    featured = engineer_features(cleaned)
    run_eda(featured)

    out_cols = ID_COLUMNS + FEATURE_COLUMNS + [LABEL_COLUMN, "merchant_category"]
    featured[out_cols].to_csv(OUT_PATH, index=False)
    print(f"\nSaved processed dataset -> {OUT_PATH} ({len(featured)} rows, "
          f"{len(FEATURE_COLUMNS)} features)")
