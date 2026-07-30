"""
IntelliBank AI - Phase 6 (Backend): Pydantic models for request validation.
"""
from typing import Optional, List
from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    transaction_id: str
    account_id: str
    timestamp: str  # ISO8601
    amount: float = Field(gt=0)
    merchant_category: str
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    is_night: int = Field(ge=0, le=1)
    amount_zscore_acct: float
    amount_ratio_acct: float
    geo_distance_km: float = Field(ge=0)
    geo_anomaly: int = Field(ge=0, le=1)
    velocity_1h: int = Field(ge=0)
    merchant_risk_flag: int = Field(ge=0, le=1)
    merchant_category_freq: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    transaction_id: str
    probability: float
    predicted_label: int
    model_name: str


class SHAPFeature(BaseModel):
    feature: str
    label: str
    value: float
    shap_contribution: float
    direction: str


class ExplanationResponse(BaseModel):
    transaction_id: str
    top_features: List[SHAPFeature]


class ReportResponse(BaseModel):
    transaction_id: str
    analyst_summary: str
    compliance_summary: str
    recommended_action: str
    action_code: str


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class TransactionSearchResult(BaseModel):
    transaction_id: str
    account_id: str
    timestamp: str
    amount: float
    probability: Optional[float] = None
    predicted_label: Optional[int] = None
