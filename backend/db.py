"""
IntelliBank AI - Phase 8 (Database)

SQLAlchemy models matching the roadmap's schema: users, transactions,
predictions, reports, audit_logs. Uses SQLite for the demo (zero setup);
point DATABASE_URL at Postgres in production -- the models are identical,
only the connection string changes (see docker-compose.yml).
"""
import os
import datetime as dt
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime, Boolean,
    ForeignKey, Text, Index,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "sqlite:///C:/Users/DELL/Downloads/files (5)/IntelliBank_AI_Project/intellibank/backend/intellibank.db"
)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    hashed_password = Column(String(256), nullable=False)
    role = Column(String(32), nullable=False, default="analyst")  # analyst | manager
    created_at = Column(DateTime, default=dt.datetime.utcnow)


class Transaction(Base):
    __tablename__ = "transactions"
    id = Column(Integer, primary_key=True)
    transaction_id = Column(String(32), unique=True, nullable=False, index=True)
    account_id = Column(String(32), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    amount = Column(Float, nullable=False)
    merchant_category = Column(String(64))
    hour_of_day = Column(Integer)
    day_of_week = Column(Integer)
    is_night = Column(Integer)
    amount_zscore_acct = Column(Float)
    amount_ratio_acct = Column(Float)
    geo_distance_km = Column(Float)
    geo_anomaly = Column(Integer)
    velocity_1h = Column(Integer)
    merchant_risk_flag = Column(Integer)
    merchant_category_freq = Column(Float)

    predictions = relationship("Prediction", back_populates="transaction")


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    transaction_id = Column(String(32), ForeignKey("transactions.transaction_id"), index=True)
    probability = Column(Float, nullable=False)
    predicted_label = Column(Integer, nullable=False)
    model_name = Column(String(64), nullable=False)
    shap_explanation_json = Column(Text)  # cached top-K SHAP features
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    transaction = relationship("Transaction", back_populates="predictions")
    report = relationship("Report", back_populates="prediction", uselist=False)


class Report(Base):
    __tablename__ = "reports"
    id = Column(Integer, primary_key=True)
    prediction_id = Column(Integer, ForeignKey("predictions.id"), index=True)
    analyst_summary = Column(Text)
    compliance_summary = Column(Text)
    recommended_action = Column(Text)
    action_code = Column(String(32))
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    prediction = relationship("Prediction", back_populates="report")


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    transaction_id = Column(String(32), index=True)
    action = Column(String(64), nullable=False)  # e.g. viewed, escalated, approved
    details = Column(Text)
    created_at = Column(DateTime, default=dt.datetime.utcnow, index=True)


Index("ix_txn_amount_time", Transaction.amount, Transaction.timestamp)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


if __name__ == "__main__":
    init_db()
    print(f"Initialized database at {DATABASE_URL}")
