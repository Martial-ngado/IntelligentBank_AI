"""
IntelliBank AI - Phase 9 (Testing)
pytest suite covering API endpoints, edge cases, and auth failures.
Run with: pytest tests/test_api.py -v
"""
import os
import sys
import pytest

sys.path.insert(0, "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank")

TEST_DB = "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/backend/test_pytest.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB}"

from fastapi.testclient import TestClient
from backend.main import app


@pytest.fixture(scope="module")
def client():
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)
    with TestClient(app) as c:
        yield c
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)


@pytest.fixture(scope="module")
def auth_token(client):
    r = client.post("/auth/register", json={"username": "pytest_user", "password": "Secret123!"})
    assert r.status_code == 200
    return r.json()["access_token"]


VALID_TXN = {
    "transaction_id": "TXN_PYTEST_001",
    "account_id": "ACC999999",
    "timestamp": "2026-07-30T10:00:00",
    "amount": 100.0,
    "merchant_category": "grocery",
    "hour_of_day": 10,
    "day_of_week": 2,
    "is_night": 0,
    "amount_zscore_acct": 0.1,
    "amount_ratio_acct": 1.0,
    "geo_distance_km": 2.0,
    "geo_anomaly": 0,
    "velocity_1h": 1,
    "merchant_risk_flag": 0,
    "merchant_category_freq": 0.4,
}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_register_duplicate_username(client, auth_token):
    r = client.post("/auth/register", json={"username": "pytest_user", "password": "x"})
    assert r.status_code == 400


def test_login_wrong_password(client, auth_token):
    r = client.post("/auth/login", json={"username": "pytest_user", "password": "wrong"})
    assert r.status_code == 401


def test_predict_requires_auth(client):
    r = client.post("/predict", json=VALID_TXN)
    assert r.status_code == 401


def test_predict_success(client, auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    r = client.post("/predict", json=VALID_TXN, headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["predicted_label"] in (0, 1)


def test_predict_rejects_invalid_amount(client, auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    bad_txn = dict(VALID_TXN, transaction_id="TXN_BAD_AMOUNT", amount=-50.0)
    r = client.post("/predict", json=bad_txn, headers=headers)
    assert r.status_code == 422  # pydantic validation error, amount must be > 0


def test_predict_rejects_invalid_hour(client, auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    bad_txn = dict(VALID_TXN, transaction_id="TXN_BAD_HOUR", hour_of_day=25)
    r = client.post("/predict", json=bad_txn, headers=headers)
    assert r.status_code == 422


def test_explain_unknown_transaction(client, auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    r = client.get("/explain/TXN_DOES_NOT_EXIST", headers=headers)
    assert r.status_code == 404


def test_full_flow_explain_and_report(client, auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    client.post("/predict", json=VALID_TXN, headers=headers)

    r = client.get(f"/explain/{VALID_TXN['transaction_id']}", headers=headers)
    assert r.status_code == 200
    assert len(r.json()["top_features"]) > 0

    r = client.get(f"/report/{VALID_TXN['transaction_id']}", headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["analyst_summary"]
    assert body["recommended_action"]


def test_search_filters_by_account(client, auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    r = client.get("/transactions/search", params={"account_id": VALID_TXN["account_id"]}, headers=headers)
    assert r.status_code == 200
    results = r.json()
    assert all(t["account_id"] == VALID_TXN["account_id"] for t in results)


def test_invalid_token_rejected(client):
    r = client.get("/explain/anything", headers={"Authorization": "Bearer not-a-real-token"})
    assert r.status_code == 401
