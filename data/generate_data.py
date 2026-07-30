"""
IntelliBank AI - Phase 2 (Data)
Synthetic transaction dataset generator.

This sandbox has no network access to Kaggle/IEEE-CIS, so we generate a
synthetic dataset that mimics the statistical shape of real card-fraud data:
- ~0.6% fraud rate (heavy class imbalance, like the Kaggle Credit Card Fraud set)
- Fraud correlated with: odd hours, high amount relative to account history,
  high transaction velocity, new/rare merchant categories, geo distance anomalies
To swap in a real dataset (IEEE-CIS / PaySim / Kaggle Credit Card Fraud), just
replace this script's output with the real CSV using the same column names,
or adjust ml/train_models.py's FEATURE_COLUMNS.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG = np.random.default_rng(42)
N_ACCOUNTS = 2000
N_TRANSACTIONS = 60000
FRAUD_RATE = 0.006

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "travel", "restaurant", "utilities",
    "online_retail", "gas_station", "jewelry", "gambling", "crypto_exchange",
]
HIGH_RISK_CATEGORIES = {"jewelry", "gambling", "crypto_exchange", "electronics"}


def generate_accounts(n=N_ACCOUNTS):
    return pd.DataFrame({
        "account_id": [f"ACC{100000+i}" for i in range(n)],
        "home_lat": RNG.uniform(24.0, 49.0, n),
        "home_lon": RNG.uniform(-124.0, -67.0, n),
        "avg_txn_amount": RNG.gamma(2.0, 60, n) + 20,      # typical spend baseline
        "avg_daily_txns": RNG.poisson(3, n) + 1,
    })


def generate_transactions(accounts, n=N_TRANSACTIONS, fraud_rate=FRAUD_RATE):
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud
    rows = []
    start_time = datetime(2025, 1, 1)

    acc_idx = RNG.integers(0, len(accounts), n)

    for i in range(n):
        acc = accounts.iloc[acc_idx[i]]
        is_fraud = 1 if i < n_fraud else 0
        ts = start_time + timedelta(minutes=int(RNG.integers(0, 60 * 24 * 180)))

        if is_fraud:
            # fraud patterns: odd hours, amount spikes, risky categories, geo jump, high velocity
            hour = RNG.choice([0, 1, 2, 3, 4, 23], p=[0.2, 0.2, 0.2, 0.15, 0.15, 0.1])
            ts = ts.replace(hour=int(hour))
            amount = acc["avg_txn_amount"] * RNG.uniform(3, 15)
            category = RNG.choice(list(HIGH_RISK_CATEGORIES))
            lat = acc["home_lat"] + RNG.uniform(-15, 15)
            lon = acc["home_lon"] + RNG.uniform(-15, 15)
            velocity_1h = RNG.integers(3, 12)
        else:
            hour = int(RNG.normal(14, 5)) % 24
            ts = ts.replace(hour=hour)
            amount = max(1.0, RNG.normal(acc["avg_txn_amount"], acc["avg_txn_amount"] * 0.3))
            category = RNG.choice(MERCHANT_CATEGORIES)
            lat = acc["home_lat"] + RNG.normal(0, 0.5)
            lon = acc["home_lon"] + RNG.normal(0, 0.5)
            velocity_1h = RNG.integers(0, 3)

        rows.append({
            "transaction_id": f"TXN{i:07d}",
            "account_id": acc["account_id"],
            "timestamp": ts,
            "amount": round(float(amount), 2),
            "merchant_category": category,
            "txn_lat": round(float(lat), 4),
            "txn_lon": round(float(lon), 4),
            "home_lat": acc["home_lat"],
            "home_lon": acc["home_lon"],
            "avg_txn_amount": acc["avg_txn_amount"],
            "velocity_1h": int(velocity_1h),
            "is_fraud": is_fraud,
        })

    df = pd.DataFrame(rows)
    # shuffle so fraud isn't front-loaded
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # inject a bit of real-world messiness for Phase 2 cleaning steps to matter
    dup_idx = RNG.choice(df.index, size=50, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)  # duplicates
    missing_idx = RNG.choice(df.index, size=80, replace=False)
    df.loc[missing_idx, "merchant_category"] = np.nan  # missing values

    return df


if __name__ == "__main__":
    accounts = generate_accounts()
    txns = generate_transactions(accounts)
    accounts.to_csv("C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/data/accounts.csv", index=False)
    txns.to_csv("C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/data/transactions_raw.csv", index=False)
    print(f"Generated {len(accounts)} accounts and {len(txns)} transactions "
          f"({txns['is_fraud'].mean()*100:.3f}% fraud)")
