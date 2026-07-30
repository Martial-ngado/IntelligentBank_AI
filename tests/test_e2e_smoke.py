"""
IntelliBank AI - Phase 9 (Testing)
End-to-end smoke test: register -> login -> predict -> explain -> report -> search.
Run with: python3 tests/test_e2e_smoke.py
"""
import sys
import os
import json

sys.path.insert(0, "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank")
os.environ["DATABASE_URL"] = "sqlite:///C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/backend/test_smoke.db"

# fresh DB for the smoke test
db_path = "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/backend/test_smoke.db"
if os.path.exists(db_path):
    os.remove(db_path)

from fastapi.testclient import TestClient
from backend.main import app


def main():
    global client
    print("1) Health check...")
    r = client.get("/health")
    assert r.status_code == 200, r.text
    print("   ", r.json())

    print("2) Register a new analyst...")
    r = client.post("/auth/register", json={"username": "smoke_tester", "password": "TestPass123!"})
    assert r.status_code == 200, r.text
    token = r.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    print("    got token, len=", len(token))

    print("3) Predict on a high-risk-looking transaction...")
    txn = {
        "transaction_id": "TXN_SMOKE_001",
        "account_id": "ACC100001",
        "timestamp": "2026-07-30T02:15:00",
        "amount": 2400.00,
        "merchant_category": "crypto_exchange",
        "hour_of_day": 2,
        "day_of_week": 3,
        "is_night": 1,
        "amount_zscore_acct": 8.5,
        "amount_ratio_acct": 9.2,
        "geo_distance_km": 1200.0,
        "geo_anomaly": 1,
        "velocity_1h": 6,
        "merchant_risk_flag": 1,
        "merchant_category_freq": 0.05,
    }
    r = client.post("/predict", json=txn, headers=headers)
    assert r.status_code == 200, r.text
    pred = r.json()
    print("   ", pred)
    assert 0.0 <= pred["probability"] <= 1.0

    print("4) Explain the prediction (SHAP)...")
    r = client.get(f"/explain/{txn['transaction_id']}", headers=headers)
    assert r.status_code == 200, r.text
    explanation = r.json()
    print("    top features:", [f["label"] for f in explanation["top_features"]])
    assert len(explanation["top_features"]) > 0

    print("5) Generate investigation report (GenAI)...")
    r = client.get(f"/report/{txn['transaction_id']}", headers=headers)
    assert r.status_code == 200, r.text
    report = r.json()
    print("    analyst_summary:", report["analyst_summary"])
    print("    recommended_action:", report["recommended_action"])
    assert report["analyst_summary"]

    print("6) Search transactions by account...")
    r = client.get("/transactions/search", params={"account_id": "ACC100001"}, headers=headers)
    assert r.status_code == 200, r.text
    results = r.json()
    print(f"    found {len(results)} matching transaction(s)")
    assert any(t["transaction_id"] == "TXN_SMOKE_001" for t in results)

    print("7) Auth failure check (no token)...")
    r = client.get(f"/explain/{txn['transaction_id']}")
    assert r.status_code == 401, r.text
    print("    correctly rejected with 401")

    print("\nALL SMOKE TESTS PASSED ✅")


if __name__ == "__main__":
    with TestClient(app) as client:
        main()
