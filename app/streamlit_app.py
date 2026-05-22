"""
app/streamlit_app.py
────────────────────
Interactive Streamlit dashboard for the Insurance Claims ML project.

Users can input claim details through a polished form and receive:
  • A **fraud-risk prediction** (classification)
  • An **estimated settlement time** (regression)

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
import pickle
import math

import numpy as np
import pandas as pd
import streamlit as st

# ═══════════════════════════════════════════════════════════════════════════════
# PATH SETUP  — ensure `src` is importable regardless of CWD
# ═══════════════════════════════════════════════════════════════════════════════
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CLF_PATH = os.path.join(PROJECT_ROOT, "models", "claims_classifier.pkl")
REG_PATH = os.path.join(PROJECT_ROOT, "models", "settlement_regressor.pkl")

# ═══════════════════════════════════════════════════════════════════════════════
# LABEL-ENCODER MAPPINGS  — exact same order scikit-learn produced at training
# ═══════════════════════════════════════════════════════════════════════════════

MAKE_MAP = {
    "Accura": 0, "BMW": 1, "Chevrolet": 2, "Dodge": 3, "Ferrari": 4,
    "Ford": 5, "Honda": 6, "Jaguar": 7, "Lexus": 8, "Mazda": 9,
    "Mecedes": 10, "Mercury": 11, "Nisson": 12, "Pontiac": 13,
    "Porche": 14, "Saab": 15, "Saturn": 16, "Toyota": 17, "VW": 18,
}
ACCIDENT_AREA_MAP = {"Rural": 0, "Urban": 1}
SEX_MAP = {"Female": 0, "Male": 1}
MARITAL_MAP = {"Divorced": 0, "Married": 1, "Single": 2, "Widow": 3}
FAULT_MAP = {"Policy Holder": 0, "Third Party": 1}
POLICY_TYPE_MAP = {
    "Sedan - All Perils": 0, "Sedan - Collision": 1, "Sedan - Liability": 2,
    "Sport - All Perils": 3, "Sport - Collision": 4, "Sport - Liability": 5,
    "Utility - All Perils": 6, "Utility - Collision": 7, "Utility - Liability": 8,
}
VEHICLE_CAT_MAP = {"Sedan": 0, "Sport": 1, "Utility": 2}
AGENT_MAP = {"External": 0, "Internal": 1}
BASE_POLICY_MAP = {"All Perils": 0, "Collision": 1, "Liability": 2}

# Ordinal mid-point maps (same as src/preprocess.py)
VEHICLE_PRICE_MAP = {
    "Less than $20,000": 15_000, "$20,000 – $29,000": 24_500,
    "$30,000 – $39,000": 34_500, "$40,000 – $59,000": 49_500,
    "$60,000 – $69,000": 64_500, "More than $69,000": 80_000,
}
DAYS_POLICY_ACCIDENT_MAP = {
    "None": 0, "1 to 7 days": 4, "8 to 15 days": 11.5,
    "15 to 30 days": 22.5, "More than 30 days": 45,
}
DAYS_POLICY_CLAIM_MAP = {
    "None": 0, "8 to 15 days": 11.5,
    "15 to 30 days": 22.5, "More than 30 days": 45,
}
PAST_CLAIMS_MAP = {
    "None": 0, "1": 1, "2 to 4": 3, "More than 4": 6,
}
AGE_OF_VEHICLE_MAP = {
    "New": 0, "2 years": 2, "3 years": 3, "4 years": 4,
    "5 years": 5, "6 years": 6, "7 years": 7, "More than 7 years": 9,
}
AGE_POLICY_HOLDER_MAP = {
    "16–17": 16.5, "18–20": 19, "21–25": 23, "26–30": 28,
    "31–35": 33, "36–40": 38, "41–50": 45.5, "51–65": 58, "Over 65": 70,
}
SUPPLEMENTS_MAP = {
    "None": 0, "1 to 2": 1.5, "3 to 5": 4, "More than 5": 7,
}
ADDRESS_CHANGE_MAP = {
    "No change": 0, "Under 6 months": 0.25,
    "1 year": 1, "2 to 3 years": 2.5, "4 to 8 years": 6,
}
NUM_CARS_MAP = {
    "1 vehicle": 1, "2 vehicles": 2, "3 to 4": 3.5,
    "5 to 8": 6.5, "More than 8": 10,
}

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
DAY_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading models …")
def load_models():
    """Load the pickled classifier and regressor (cached across reruns)."""
    clf = pickle.load(open(CLF_PATH, "rb"))
    reg = pickle.load(open(REG_PATH, "rb"))
    return clf, reg


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE BUILDER  — mirrors src/preprocess.build_features at inference time
# ═══════════════════════════════════════════════════════════════════════════════

# Exact column order the model was trained on (39 features)
FEATURE_COLS = [
    "WeekOfMonth", "Make", "AccidentArea", "WeekOfMonthClaimed",
    "Sex", "MaritalStatus", "Age", "Fault", "PolicyType",
    "VehicleCategory", "VehiclePrice", "RepNumber", "Deductible",
    "DriverRating", "Days_Policy_Accident", "Days_Policy_Claim",
    "PastNumberOfClaims", "AgeOfVehicle", "AgeOfPolicyHolder",
    "PoliceReportFiled", "WitnessPresent", "AgentType",
    "NumberOfSuppliments", "AddressChange_Claim", "NumberOfCars",
    "Year", "BasePolicy", "Month_num", "MonthClaimed_num",
    "Quarter_accident", "Quarter_claimed", "DayOfWeek_num",
    "DayOfWeekClaimed_num", "IsWeekendAccident", "IsWeekendClaim",
    "ClaimCategory", "Deductible_per_Age", "PastClaims_x_Supplements",
    "MonthClaim_lag",
]


def build_single_row(inputs: dict) -> pd.DataFrame:
    """
    Convert the UI inputs dict into a single-row DataFrame with the
    exact 39 columns and encoding the models expect.
    """
    month_num = inputs["month_num"]
    month_claimed_num = inputs["month_claimed_num"]
    day_num = inputs["day_of_week_num"]
    day_claimed_num = inputs["day_of_week_claimed_num"]

    vehicle_cat = inputs["vehicle_category"]
    base_policy = inputs["base_policy"]

    # Derived features (same logic as preprocess.py)
    quarter_accident = int(math.ceil(month_num / 3))
    quarter_claimed = int(math.ceil(month_claimed_num / 3))
    is_weekend_acc = int(day_num >= 6)
    is_weekend_claim = int(day_claimed_num >= 6)
    claim_category = vehicle_cat * 10 + base_policy  # composite
    deductible_per_age = inputs["deductible"] / max(inputs["age"], 1)
    past_x_supp = inputs["past_claims"] * inputs["supplements"]
    raw_lag = month_claimed_num - month_num
    month_claim_lag = raw_lag if raw_lag >= 0 else raw_lag + 12
    settlement_time = inputs["days_policy_claim"] - inputs["days_policy_accident"]

    row = {
        "WeekOfMonth": inputs["week_of_month"],
        "Make": inputs["make"],
        "AccidentArea": inputs["accident_area"],
        "WeekOfMonthClaimed": inputs["week_of_month_claimed"],
        "Sex": inputs["sex"],
        "MaritalStatus": inputs["marital_status"],
        "Age": inputs["age"],
        "Fault": inputs["fault"],
        "PolicyType": inputs["policy_type"],
        "VehicleCategory": vehicle_cat,
        "VehiclePrice": inputs["vehicle_price"],
        "RepNumber": inputs["rep_number"],
        "Deductible": inputs["deductible"],
        "DriverRating": inputs["driver_rating"],
        "Days_Policy_Accident": inputs["days_policy_accident"],
        "Days_Policy_Claim": inputs["days_policy_claim"],
        "PastNumberOfClaims": inputs["past_claims"],
        "AgeOfVehicle": inputs["age_of_vehicle"],
        "AgeOfPolicyHolder": inputs["age_of_policy_holder"],
        "PoliceReportFiled": inputs["police_report"],
        "WitnessPresent": inputs["witness"],
        "AgentType": inputs["agent_type"],
        "NumberOfSuppliments": inputs["supplements"],
        "AddressChange_Claim": inputs["address_change"],
        "NumberOfCars": inputs["num_cars"],
        "Year": inputs["year"],
        "BasePolicy": base_policy,
        "Month_num": month_num,
        "MonthClaimed_num": month_claimed_num,
        "Quarter_accident": quarter_accident,
        "Quarter_claimed": quarter_claimed,
        "DayOfWeek_num": day_num,
        "DayOfWeekClaimed_num": day_claimed_num,
        "IsWeekendAccident": is_weekend_acc,
        "IsWeekendClaim": is_weekend_claim,
        "ClaimCategory": claim_category,
        "Deductible_per_Age": deductible_per_age,
        "PastClaims_x_Supplements": past_x_supp,
        "MonthClaim_lag": month_claim_lag,
    }

    return pd.DataFrame([row], columns=FEATURE_COLS)


# ═══════════════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── Page config ──────────────────────────────────────────────────────
    st.set_page_config(
        page_title="Insurance Claims Predictor",
        page_icon="🛡️",
        layout="wide",
    )

    # ── Custom CSS for a polished look ───────────────────────────────────
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Global font */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Header gradient bar */
    .header-bar {
        background: linear-gradient(135deg, #4361ee 0%, #7209b7 50%, #f72585 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .header-bar h1 { margin: 0; font-size: 2rem; font-weight: 700; }
    .header-bar p  { margin: 0.4rem 0 0; opacity: 0.9; font-size: 1.05rem; }

    /* Result cards */
    .result-card {
        border-radius: 14px;
        padding: 1.6rem 2rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 20px rgba(0,0,0,.08);
    }
    .result-fraud-low  { background: linear-gradient(135deg, #d3f9d8 0%, #e6fcf5 100%); border-left: 5px solid #2f9e44; }
    .result-fraud-high { background: linear-gradient(135deg, #ffe3e3 0%, #fff5f5 100%); border-left: 5px solid #e03131; }
    .result-settle     { background: linear-gradient(135deg, #dbe4ff 0%, #edf2ff 100%); border-left: 5px solid #4361ee; }

    .result-card h3 { margin: 0 0 .5rem; font-weight: 700; }
    .result-card .big-num { font-size: 2.2rem; font-weight: 700; margin: .3rem 0; }
    .result-card .explain { opacity: 0.75; font-size: 0.92rem; line-height: 1.5; }

    /* Section labels */
    .section-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #868e96;
        margin-bottom: 0.3rem;
    }

    /* Footer */
    .footer {
        margin-top: 3rem;
        padding: 1.5rem 2rem;
        background: #f8f9fa;
        border-radius: 12px;
        font-size: 0.88rem;
        color: #495057;
    }
    .footer code {
        background: #e9ecef;
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ───────────────────────────────────────────────────────────
    st.markdown("""
    <div class="header-bar">
        <h1>🛡️ Insurance Claims Predictor</h1>
        <p>Enter claim details below to assess <b>fraud risk</b> and estimate <b>settlement time</b>.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load models ──────────────────────────────────────────────────────
    clf_model, reg_model = load_models()

    # ── Input form — three-column layout ─────────────────────────────────
    st.markdown('<p class="section-label">📝 Claim Details</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### 👤 Claimant Info")
        sex = st.selectbox("Sex", list(SEX_MAP.keys()))
        age = st.slider("Age", 16, 80, 35)
        marital = st.selectbox("Marital Status", list(MARITAL_MAP.keys()))
        age_holder = st.selectbox("Policy Holder Age Group", list(AGE_POLICY_HOLDER_MAP.keys()), index=3)
        driver_rating = st.selectbox("Driver Rating", [1, 2, 3, 4], index=1)

    with col2:
        st.markdown("##### 🚗 Vehicle & Policy")
        make = st.selectbox("Vehicle Make", list(MAKE_MAP.keys()), index=6)
        vehicle_cat = st.selectbox("Vehicle Category", list(VEHICLE_CAT_MAP.keys()))
        vehicle_price = st.selectbox("Vehicle Price", list(VEHICLE_PRICE_MAP.keys()), index=2)
        policy_type = st.selectbox("Policy Type", list(POLICY_TYPE_MAP.keys()), index=1)
        base_policy = st.selectbox("Base Policy", list(BASE_POLICY_MAP.keys()), index=1)
        deductible = st.selectbox("Deductible ($)", [300, 400, 500, 700], index=1)

    with col3:
        st.markdown("##### 📋 Claim Circumstances")
        fault = st.selectbox("Fault", list(FAULT_MAP.keys()))
        accident_area = st.selectbox("Accident Area", list(ACCIDENT_AREA_MAP.keys()))
        police = st.selectbox("Police Report Filed?", ["No", "Yes"])
        witness = st.selectbox("Witness Present?", ["No", "Yes"])
        agent_type = st.selectbox("Agent Type", list(AGENT_MAP.keys()))
        past_claims = st.selectbox("Past Number of Claims", list(PAST_CLAIMS_MAP.keys()), index=0)

    st.markdown("---")

    # ── Second row of inputs ─────────────────────────────────────────────
    st.markdown('<p class="section-label">📅 Dates & Timing</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        acc_month = st.selectbox("Accident Month", MONTH_NAMES, index=0)
        acc_day = st.selectbox("Accident Day", DAY_NAMES, index=2)
        week_of_month = st.selectbox("Week of Month (accident)", [1, 2, 3, 4, 5], index=0)

    with c2:
        claim_month = st.selectbox("Claim Filed Month", MONTH_NAMES, index=0)
        claim_day = st.selectbox("Claim Filed Day", DAY_NAMES, index=0)
        week_of_month_claimed = st.selectbox("Week of Month (claimed)", [1, 2, 3, 4, 5], index=0)

    with c3:
        days_pa = st.selectbox("Days: Policy → Accident", list(DAYS_POLICY_ACCIDENT_MAP.keys()), index=4)
        days_pc = st.selectbox("Days: Policy → Claim", list(DAYS_POLICY_CLAIM_MAP.keys()), index=3)
        year = st.selectbox("Policy Year", [1994, 1995, 1996], index=0)

    with c4:
        age_vehicle = st.selectbox("Age of Vehicle", list(AGE_OF_VEHICLE_MAP.keys()), index=2)
        supplements = st.selectbox("Number of Supplements", list(SUPPLEMENTS_MAP.keys()), index=0)
        address_change = st.selectbox("Address Change at Claim", list(ADDRESS_CHANGE_MAP.keys()), index=1)
        num_cars = st.selectbox("Number of Cars", list(NUM_CARS_MAP.keys()), index=0)
        rep_number = st.slider("Rep Number", 1, 16, 8)

    # ── Predict button ───────────────────────────────────────────────────
    st.markdown("")
    predict_clicked = st.button("🔍  Predict", type="primary", use_container_width=True)

    if predict_clicked:
        # Assemble all inputs into a dict matching our encoder maps
        inputs = {
            "week_of_month": week_of_month,
            "make": MAKE_MAP[make],
            "accident_area": ACCIDENT_AREA_MAP[accident_area],
            "week_of_month_claimed": week_of_month_claimed,
            "sex": SEX_MAP[sex],
            "marital_status": MARITAL_MAP[marital],
            "age": age,
            "fault": FAULT_MAP[fault],
            "policy_type": POLICY_TYPE_MAP[policy_type],
            "vehicle_category": VEHICLE_CAT_MAP[vehicle_cat],
            "vehicle_price": VEHICLE_PRICE_MAP[vehicle_price],
            "rep_number": rep_number,
            "deductible": deductible,
            "driver_rating": driver_rating,
            "days_policy_accident": DAYS_POLICY_ACCIDENT_MAP[days_pa],
            "days_policy_claim": DAYS_POLICY_CLAIM_MAP[days_pc],
            "past_claims": PAST_CLAIMS_MAP[past_claims],
            "age_of_vehicle": AGE_OF_VEHICLE_MAP[age_vehicle],
            "age_of_policy_holder": AGE_POLICY_HOLDER_MAP[age_holder],
            "police_report": 1 if police == "Yes" else 0,
            "witness": 1 if witness == "Yes" else 0,
            "agent_type": AGENT_MAP[agent_type],
            "supplements": SUPPLEMENTS_MAP[supplements],
            "address_change": ADDRESS_CHANGE_MAP[address_change],
            "num_cars": NUM_CARS_MAP[num_cars],
            "year": year,
            "base_policy": BASE_POLICY_MAP[base_policy],
            "month_num": MONTH_NAMES.index(acc_month) + 1,
            "month_claimed_num": MONTH_NAMES.index(claim_month) + 1,
            "day_of_week_num": DAY_NAMES.index(acc_day) + 1,
            "day_of_week_claimed_num": DAY_NAMES.index(claim_day) + 1,
        }

        # Build the feature row (39 columns, correct order)
        X_input = build_single_row(inputs)

        # ── Run predictions ──────────────────────────────────────────────
        fraud_pred = clf_model.predict(X_input)[0]
        fraud_proba = clf_model.predict_proba(X_input)[0]  # [P(no_fraud), P(fraud)]
        settle_pred = reg_model.predict(X_input)[0]

        # ── Display results ──────────────────────────────────────────────
        st.markdown("")
        r1, r2 = st.columns(2)

        with r1:
            fraud_pct = fraud_proba[1] * 100
            if fraud_pred == 0:
                st.markdown(f"""
                <div class="result-card result-fraud-low">
                    <h3>✅ Low Fraud Risk</h3>
                    <div class="big-num" style="color:#2f9e44;">{fraud_pct:.1f}%</div>
                    <p class="explain">
                        The model estimates a <b>{fraud_pct:.1f}%</b> probability that this
                        claim is fraudulent.  This falls <b>below</b> the decision threshold —
                        the claim appears legitimate based on the features provided.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card result-fraud-high">
                    <h3>⚠️ Elevated Fraud Risk</h3>
                    <div class="big-num" style="color:#e03131;">{fraud_pct:.1f}%</div>
                    <p class="explain">
                        The model estimates a <b>{fraud_pct:.1f}%</b> probability of fraud.
                        This exceeds the decision threshold — <b>further investigation is
                        recommended</b> before processing this claim.
                    </p>
                </div>
                """, unsafe_allow_html=True)

        with r2:
            settle_display = max(settle_pred, 0)  # clamp negatives
            st.markdown(f"""
            <div class="result-card result-settle">
                <h3>⏱️ Estimated Settlement Time</h3>
                <div class="big-num" style="color:#4361ee;">{settle_display:.1f} days</div>
                <p class="explain">
                    Based on the policy-to-accident and policy-to-claim intervals,
                    the regression model estimates the claim will take roughly
                    <b>{settle_display:.1f} days</b> from accident to filing.
                    Actual settlement depends on adjuster workload and claim complexity.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # ── Feature vector preview (collapsed) ───────────────────────────
        with st.expander("🔬 View raw feature vector sent to models"):
            st.dataframe(X_input.T.rename(columns={0: "Value"}), use_container_width=True)

    # ── Footer ───────────────────────────────────────────────────────────
    st.markdown("""
    <div class="footer">
        <b>How to run this app</b><br><br>
        <ol>
            <li>Activate your virtual environment:  <code>source venv/bin/activate</code></li>
            <li>Make sure models exist:  <code>python -m src.model_baseline</code></li>
            <li>Launch the dashboard:  <code>streamlit run app/streamlit_app.py</code></li>
        </ol>
        <b>Models used</b><br>
        • <code>models/claims_classifier.pkl</code> — Decision Tree (fraud detection, trained with balanced class weights)<br>
        • <code>models/settlement_regressor.pkl</code> — Linear Regression (settlement time estimation)<br><br>
        <b>Note:</b> Predictions are only as reliable as the training data.
        Always combine model output with domain expertise.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
