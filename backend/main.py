"""
IntelliBank AI - Phase 6 (Backend)

FastAPI application exposing the full ML -> SHAP -> GenAI pipeline as a
REST API, backed by a relational database with full audit logging.

Run locally:
    uvicorn backend.main:app --reload --port 8000
Docs:
    http://localhost:8000/docs
"""
import sys
import os
import json
import time
import logging
from datetime import datetime, timezone

sys.path.insert(0, "C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank")

from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from sqlalchemy.orm import Session

from backend import db as db_module
from backend.db import get_db, init_db, User, Transaction, Prediction, Report, AuditLog
from backend.auth import (
    hash_password, verify_password, create_access_token, get_current_user,
)
from backend.schemas import (
    TransactionInput, PredictionResponse, ExplanationResponse, ReportResponse,
    LoginRequest, TokenResponse, TransactionSearchResult,
)
from ml import explain as shap_module
from genai.report_generator import generate_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("intellibank")

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(
    title="IntelliBank AI",
    description="Intelligent Banking Risk & Fraud Decision Support Platform",
    version="1.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, lambda r, e: HTTPException(429, "Rate limit exceeded"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:8501").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = None
MODEL_NAME = None


@app.on_event("startup")
def startup():
    global MODEL, MODEL_NAME
    init_db()
    import joblib
    MODEL = joblib.load("C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/ml/artifacts/best_model.joblib")
    with open("C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/ml/artifacts/metrics_report.json") as f:
        MODEL_NAME = json.load(f)["best_model"]

    # seed a demo analyst account if none exists
    db = next(get_db())
    if not db.query(User).filter_by(username="analyst1").first():
        db.add(User(username="analyst1", hashed_password=hash_password("changeme123"), role="analyst"))
        db.commit()
    logger.info("IntelliBank API started. Model=%s", MODEL_NAME)


def _log_audit(db: Session, username: str, transaction_id: str, action: str, details: str = ""):
    user = db.query(User).filter_by(username=username).first()
    db.add(AuditLog(
        user_id=user.id if user else None,
        transaction_id=transaction_id,
        action=action,
        details=details,
    ))
    db.commit()


# ---------------------------------------------------------------- /auth ----
@app.post("/auth/login", response_model=TokenResponse)
@limiter.limit("10/minute")
def login(request: Request, payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter_by(username=payload.username).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token({"sub": user.username, "role": user.role})
    return TokenResponse(access_token=token)


@app.post("/auth/register", response_model=TokenResponse)
@limiter.limit("5/minute")
def register(request: Request, payload: LoginRequest, db: Session = Depends(get_db)):
    if db.query(User).filter_by(username=payload.username).first():
        raise HTTPException(status_code=400, detail="Username already exists")
    user = User(username=payload.username, hashed_password=hash_password(payload.password))
    db.add(user)
    db.commit()
    token = create_access_token({"sub": user.username, "role": user.role})
    return TokenResponse(access_token=token)


# -------------------------------------------------------------- /predict ---
@app.post("/predict", response_model=PredictionResponse)
@limiter.limit("60/minute")
def predict(
    request: Request,
    txn: TransactionInput,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    start = time.time()
    features = txn.model_dump(exclude={
        "transaction_id", "account_id", "timestamp", "merchant_category",
    })
    import pandas as pd
    feature_order = shap_module.FEATURE_COLUMNS
    x = pd.DataFrame([features])[feature_order]

    x_input = shap_module._scaler.transform(x) if shap_module.USES_SCALER else x
    probability = float(MODEL.predict_proba(x_input)[0][1])
    label = int(probability >= 0.5)

    # persist transaction + prediction
    existing = db.query(Transaction).filter_by(transaction_id=txn.transaction_id).first()
    if not existing:
        db.add(Transaction(
            transaction_id=txn.transaction_id, account_id=txn.account_id,
            timestamp=datetime.fromisoformat(txn.timestamp), amount=txn.amount,
            merchant_category=txn.merchant_category, hour_of_day=txn.hour_of_day,
            day_of_week=txn.day_of_week, is_night=txn.is_night,
            amount_zscore_acct=txn.amount_zscore_acct, amount_ratio_acct=txn.amount_ratio_acct,
            geo_distance_km=txn.geo_distance_km, geo_anomaly=txn.geo_anomaly,
            velocity_1h=txn.velocity_1h, merchant_risk_flag=txn.merchant_risk_flag,
            merchant_category_freq=txn.merchant_category_freq,
        ))
        db.commit()

    top_features = shap_module.explain_transaction(features)
    db.add(Prediction(
        transaction_id=txn.transaction_id, probability=probability, predicted_label=label,
        model_name=MODEL_NAME, shap_explanation_json=json.dumps(top_features),
    ))
    db.commit()

    _log_audit(db, user["username"], txn.transaction_id, "predicted",
               f"probability={probability:.4f}")

    latency_ms = (time.time() - start) * 1000
    logger.info("predict txn=%s prob=%.4f latency_ms=%.1f", txn.transaction_id, probability, latency_ms)

    return PredictionResponse(
        transaction_id=txn.transaction_id, probability=probability,
        predicted_label=label, model_name=MODEL_NAME,
    )


# -------------------------------------------------------------- /explain ---
@app.get("/explain/{transaction_id}", response_model=ExplanationResponse)
@limiter.limit("60/minute")
def explain(
    request: Request,
    transaction_id: str,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    pred = (
        db.query(Prediction)
        .filter_by(transaction_id=transaction_id)
        .order_by(Prediction.created_at.desc())
        .first()
    )
    if not pred:
        raise HTTPException(status_code=404, detail="No prediction found for this transaction")
    top_features = json.loads(pred.shap_explanation_json)
    _log_audit(db, user["username"], transaction_id, "viewed_explanation")
    return ExplanationResponse(transaction_id=transaction_id, top_features=top_features)


# --------------------------------------------------------------- /report ---
@app.get("/report/{transaction_id}", response_model=ReportResponse)
@limiter.limit("60/minute")
def report(
    request: Request,
    transaction_id: str,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    pred = (
        db.query(Prediction)
        .filter_by(transaction_id=transaction_id)
        .order_by(Prediction.created_at.desc())
        .first()
    )
    if not pred:
        raise HTTPException(status_code=404, detail="No prediction found for this transaction")

    existing_report = db.query(Report).filter_by(prediction_id=pred.id).first()
    if existing_report:
        rep = existing_report
    else:
        top_features = json.loads(pred.shap_explanation_json)
        generated = generate_report(pred.probability, top_features)
        rep = Report(
            prediction_id=pred.id,
            analyst_summary=generated["analyst_summary"],
            compliance_summary=generated["compliance_summary"],
            recommended_action=generated["recommended_action"],
            action_code=generated["action_code"],
        )
        db.add(rep)
        db.commit()

    _log_audit(db, user["username"], transaction_id, "viewed_report")
    return ReportResponse(
        transaction_id=transaction_id,
        analyst_summary=rep.analyst_summary,
        compliance_summary=rep.compliance_summary,
        recommended_action=rep.recommended_action,
        action_code=rep.action_code,
    )


# ------------------------------------------------------ /transactions/search
@app.get("/transactions/search", response_model=list[TransactionSearchResult])
@limiter.limit("60/minute")
def search_transactions(
    request: Request,
    account_id: str | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    min_probability: float | None = None,
    limit: int = 50,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    q = db.query(Transaction, Prediction).outerjoin(
        Prediction, Prediction.transaction_id == Transaction.transaction_id
    )
    if account_id:
        q = q.filter(Transaction.account_id == account_id)
    if min_amount is not None:
        q = q.filter(Transaction.amount >= min_amount)
    if max_amount is not None:
        q = q.filter(Transaction.amount <= max_amount)
    if min_probability is not None:
        q = q.filter(Prediction.probability >= min_probability)

    results = q.order_by(Transaction.timestamp.desc()).limit(min(limit, 200)).all()
    return [
        TransactionSearchResult(
            transaction_id=t.transaction_id, account_id=t.account_id,
            timestamp=t.timestamp.isoformat(), amount=t.amount,
            probability=p.probability if p else None,
            predicted_label=p.predicted_label if p else None,
        )
        for t, p in results
    ]


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}
