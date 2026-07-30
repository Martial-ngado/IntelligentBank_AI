"""
IntelliBank AI - Phase 7 (Frontend)
Analyst dashboard: login, transaction scoring, SHAP explanations,
AI-generated investigation report, and a simple analytics view.

Run with: streamlit run frontend/app.py
Requires the backend API running at API_BASE (default http://localhost:8000).
"""
import os
import requests
import streamlit as st
import pandas as pd

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="IntelliBank AI", page_icon="🏦", layout="wide")

if "token" not in st.session_state:
    st.session_state.token = None
if "username" not in st.session_state:
    st.session_state.username = None


def auth_headers():
    return {"Authorization": f"Bearer {st.session_state.token}"}


def login_view():
    st.title("🏦 IntelliBank AI — Analyst Login")
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username", value="analyst1")
            password = st.text_input("Password", type="password", value="changeme123")
            submitted = st.form_submit_button("Log in")
        if submitted:
            try:
                r = requests.post(f"{API_BASE}/auth/login",
                                   json={"username": username, "password": password}, timeout=10)
                if r.status_code == 200:
                    st.session_state.token = r.json()["access_token"]
                    st.session_state.username = username
                    st.rerun()
                else:
                    st.error(f"Login failed: {r.json().get('detail')}")
            except requests.exceptions.ConnectionError:
                st.error(f"Cannot reach API at {API_BASE}. Is the backend running?")

    with tab_register:
        with st.form("register_form"):
            new_user = st.text_input("Choose a username")
            new_pass = st.text_input("Choose a password", type="password")
            reg_submitted = st.form_submit_button("Create account")
        if reg_submitted:
            r = requests.post(f"{API_BASE}/auth/register",
                               json={"username": new_user, "password": new_pass}, timeout=10)
            if r.status_code == 200:
                st.success("Account created — you can log in now.")
            else:
                st.error(r.json().get("detail", "Registration failed"))


def score_transaction_view():
    st.header("🔍 Score a Transaction")
    st.caption("Feed raw transaction details in; the platform engineers features, "
               "scores fraud risk, explains it, and drafts an investigation report.")

    col1, col2, col3 = st.columns(3)
    with col1:
        transaction_id = st.text_input("Transaction ID", value="TXN_DEMO_001")
        account_id = st.text_input("Account ID", value="ACC100001")
        amount = st.number_input("Amount ($)", min_value=0.01, value=250.0)
        merchant_category = st.selectbox("Merchant category", [
            "grocery", "electronics", "travel", "restaurant", "utilities",
            "online_retail", "gas_station", "jewelry", "gambling", "crypto_exchange",
        ])
    with col2:
        hour_of_day = st.slider("Hour of day", 0, 23, 14)
        day_of_week = st.slider("Day of week (0=Mon)", 0, 6, 2)
        velocity_1h = st.slider("Transactions in past hour", 0, 15, 1)
        geo_distance_km = st.number_input("Distance from home (km)", min_value=0.0, value=5.0)
    with col3:
        amount_ratio_acct = st.number_input("Amount ÷ account's typical spend", min_value=0.0, value=1.2)
        amount_zscore_acct = st.number_input("Amount z-score vs. account history", value=0.5)
        merchant_category_freq = st.slider("Merchant category commonness", 0.0, 1.0, 0.3)

    is_night = 1 if hour_of_day in [0, 1, 2, 3, 4, 23] else 0
    geo_anomaly = 1 if geo_distance_km > 500 else 0
    merchant_risk_flag = 1 if merchant_category in {"jewelry", "gambling", "crypto_exchange", "electronics"} else 0

    if st.button("🚨 Score Transaction", type="primary"):
        payload = {
            "transaction_id": transaction_id, "account_id": account_id,
            "timestamp": "2026-07-30T12:00:00", "amount": amount,
            "merchant_category": merchant_category, "hour_of_day": hour_of_day,
            "day_of_week": day_of_week, "is_night": is_night,
            "amount_zscore_acct": amount_zscore_acct, "amount_ratio_acct": amount_ratio_acct,
            "geo_distance_km": geo_distance_km, "geo_anomaly": geo_anomaly,
            "velocity_1h": velocity_1h, "merchant_risk_flag": merchant_risk_flag,
            "merchant_category_freq": merchant_category_freq,
        }
        r = requests.post(f"{API_BASE}/predict", json=payload, headers=auth_headers(), timeout=15)
        if r.status_code != 200:
            st.error(f"Prediction failed: {r.text}")
            return
        pred = r.json()

        prob = pred["probability"]
        color = "🔴" if prob >= 0.6 else ("🟠" if prob >= 0.3 else "🟢")
        st.metric(f"{color} Fraud Probability", f"{prob*100:.1f}%", pred["predicted_label"] and "FLAGGED" or "clear")

        exp_r = requests.get(f"{API_BASE}/explain/{transaction_id}", headers=auth_headers(), timeout=15)
        rep_r = requests.get(f"{API_BASE}/report/{transaction_id}", headers=auth_headers(), timeout=15)

        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.subheader("Why was this flagged? (SHAP)")
            if exp_r.status_code == 200:
                feats = exp_r.json()["top_features"]
                df = pd.DataFrame(feats)
                df_display = df[["label", "shap_contribution", "direction"]].rename(
                    columns={"label": "Feature", "shap_contribution": "SHAP impact", "direction": "Effect"}
                )
                st.dataframe(df_display, hide_index=True, use_container_width=True)
                st.bar_chart(df.set_index("label")["shap_contribution"])
            else:
                st.warning("Explanation unavailable.")

        with col_b:
            st.subheader("AI Investigation Report")
            if rep_r.status_code == 200:
                rep = rep_r.json()
                st.markdown(f"**Analyst summary:** {rep['analyst_summary']}")
                st.markdown(f"**Compliance summary:** {rep['compliance_summary']}")
                st.success(f"**Recommended action:** {rep['recommended_action']}")
            else:
                st.warning("Report unavailable.")


def search_view():
    st.header("🔎 Transaction Search")
    col1, col2, col3 = st.columns(3)
    with col1:
        account_id = st.text_input("Filter by account ID", value="")
    with col2:
        min_prob = st.slider("Min fraud probability", 0.0, 1.0, 0.0)
    with col3:
        limit = st.number_input("Max results", min_value=1, max_value=200, value=25)

    if st.button("Search"):
        params = {"limit": limit}
        if account_id:
            params["account_id"] = account_id
        if min_prob > 0:
            params["min_probability"] = min_prob
        r = requests.get(f"{API_BASE}/transactions/search", params=params, headers=auth_headers(), timeout=15)
        if r.status_code == 200:
            results = r.json()
            if results:
                st.dataframe(pd.DataFrame(results), hide_index=True, use_container_width=True)
            else:
                st.info("No matching transactions yet — score some transactions first.")
        else:
            st.error(r.text)


def main():
    if not st.session_state.token:
        login_view()
        return

    with st.sidebar:
        st.write(f"👤 Logged in as **{st.session_state.username}**")
        if st.button("Log out"):
            st.session_state.token = None
            st.rerun()
        st.divider()
        page = st.radio("Navigate", ["Score Transaction", "Search"])

    st.title("🏦 IntelliBank AI")
    st.caption("Intelligent Banking Risk & Fraud Decision Support Platform")

    if page == "Score Transaction":
        score_transaction_view()
    else:
        search_view()


if __name__ == "__main__":
    main()
