"""
src/preprocess.py
─────────────────
Preprocessing pipeline for the insurance-claims dataset.

Public API
----------
    load_raw_data(path)  → raw pandas DataFrame
    build_features(df)   → (X: DataFrame, y_dict: dict[str, Series])

Run directly to verify shapes:
    python -m src.preprocess          (from project root)
    python src/preprocess.py          (also works)
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS — ordinal mappings & look-up tables
# ═══════════════════════════════════════════════════════════════════════════════

# Month abbreviation → integer (1 = Jan … 12 = Dec)
MONTH_MAP: dict[str, int] = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
    "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}

# Day-of-week → integer (1 = Monday … 7 = Sunday)
DAY_MAP: dict[str, int] = {
    "Monday": 1, "Tuesday": 2, "Wednesday": 3,
    "Thursday": 4, "Friday": 5, "Saturday": 6, "Sunday": 7,
}

# Ordinal columns that represent ordered bins.
# We map each label to the midpoint of its range so they become numeric.
ORDINAL_MAPS: dict[str, dict[str, float]] = {
    # How many days between policy start and the accident
    "Days_Policy_Accident": {
        "none": 0, "1 to 7": 4, "8 to 15": 11.5,
        "15 to 30": 22.5, "more than 30": 45,
    },
    # How many days between policy start and the claim filing
    "Days_Policy_Claim": {
        "none": 0, "8 to 15": 11.5,
        "15 to 30": 22.5, "more than 30": 45,
    },
    # Number of prior claims
    "PastNumberOfClaims": {
        "none": 0, "1": 1, "2 to 4": 3, "more than 4": 6,
    },
    # Vehicle age in years
    "AgeOfVehicle": {
        "new": 0, "2 years": 2, "3 years": 3, "4 years": 4,
        "5 years": 5, "6 years": 6, "7 years": 7, "more than 7": 9,
    },
    # Policy holder age bracket → midpoint
    "AgeOfPolicyHolder": {
        "16 to 17": 16.5, "18 to 20": 19, "21 to 25": 23,
        "26 to 30": 28, "31 to 35": 33, "36 to 40": 38,
        "41 to 50": 45.5, "51 to 65": 58, "over 65": 70,
    },
    # Number of claim supplements filed
    "NumberOfSuppliments": {
        "none": 0, "1 to 2": 1.5, "3 to 5": 4, "more than 5": 7,
    },
    # How long since address changed at time of claim
    "AddressChange_Claim": {
        "no change": 0, "under 6 months": 0.25,
        "1 year": 1, "2 to 3 years": 2.5, "4 to 8 years": 6,
    },
    # Number of cars on the policy
    "NumberOfCars": {
        "1 vehicle": 1, "2 vehicles": 2, "3 to 4": 3.5,
        "5 to 8": 6.5, "more than 8": 10,
    },
    # Vehicle price bracket → midpoint (in thousands)
    "VehiclePrice": {
        "less than 20000": 15_000, "20000 to 29000": 24_500,
        "30000 to 39000": 34_500, "40000 to 59000": 49_500,
        "60000 to 69000": 64_500, "more than 69000": 80_000,
    },
}

# Simple binary columns: Yes/No or two-class strings → 0/1
BINARY_COLS: list[str] = [
    "PoliceReportFiled",   # Yes / No
    "WitnessPresent",      # Yes / No
]


# ═══════════════════════════════════════════════════════════════════════════════
# 1) LOAD RAW DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_raw_data(path: str = "data/claims_raw.csv") -> pd.DataFrame:
    """
    Read the CSV into a DataFrame, handling the UTF-8 BOM that some tools
    leave in the file.  Returns an unmodified copy of the raw data.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2) INTERNAL CLEANING HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _clean_anomalous_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix known dirty values discovered during EDA:

    • DayOfWeekClaimed / MonthClaimed contain a stray '0' (1 row) –
      we replace '0' with NaN so it can be handled later.
    • Age == 0 (320 rows) – likely missing; replace with the median age.
    """
    df = df.copy()

    # -- Stray '0' in day/month-claimed columns → NaN --------------------------
    for col in ("DayOfWeekClaimed", "MonthClaimed"):
        df[col] = df[col].replace("0", np.nan)

    # -- Age == 0 → replace with median (avoids introducing bias) --------------
    median_age = df.loc[df["Age"] > 0, "Age"].median()
    df["Age"] = df["Age"].replace(0, median_age)

    return df


def _fill_remaining_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    After cleaning, a handful of NaNs may remain (e.g. the 1 row where
    DayOfWeekClaimed / MonthClaimed were '0').  Fill them with the mode
    (most frequent value) for string columns and median for numeric columns.
    """
    df = df.copy()

    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if df[col].dtype == "object" or pd.api.types.is_string_dtype(df[col]):
            # Mode fill for categorical / string columns
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
        else:
            # Median fill for numeric columns
            df[col] = df[col].fillna(df[col].median())

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 3) ENCODING HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _encode_ordinal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map the binned string columns (e.g. '15 to 30') to their numeric
    midpoints using the ORDINAL_MAPS dictionary.  Unknown values are
    left as NaN, then forward-filled.
    """
    df = df.copy()
    for col, mapping in ORDINAL_MAPS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
            # Safety net: if any category was unexpected, fill with median
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())
    return df


def _encode_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Yes/No columns to 1/0."""
    df = df.copy()
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0}).astype(int)
    return df


def _encode_remaining_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label-encode the remaining string/object columns that were not handled
    by ordinal or binary encoding (e.g. Make, Sex, Fault, …).

    We use LabelEncoder here for simplicity.  For tree-based models this is
    fine; for linear models you'd want one-hot encoding instead.
    """
    df = df.copy()
    label_encoders: dict[str, LabelEncoder] = {}

    for col in df.select_dtypes(include=["object", "string"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le  # save if you need inverse_transform later

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 4) FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse the Month / MonthClaimed string columns into integers and
    derive seasonal indicators.

    New columns created
    -------------------
    Month_num             : 1-12  (accident month as integer)
    MonthClaimed_num      : 1-12  (claim-filing month as integer)
    Quarter_accident      : 1-4   (quarter of the accident)
    Quarter_claimed       : 1-4   (quarter the claim was filed)
    DayOfWeek_num         : 1-7   (accident day, Mon=1)
    DayOfWeekClaimed_num  : 1-7   (claim day, Mon=1)
    IsWeekendAccident     : 0/1   (accident on Sat/Sun?)
    IsWeekendClaim        : 0/1   (claim filed on Sat/Sun?)
    """
    df = df.copy()

    # --- Month integers -------------------------------------------------------
    df["Month_num"] = df["Month"].map(MONTH_MAP)
    df["MonthClaimed_num"] = df["MonthClaimed"].map(MONTH_MAP)

    # --- Quarters (ceil(month / 3)) -------------------------------------------
    df["Quarter_accident"] = np.ceil(df["Month_num"] / 3).astype(int)
    df["Quarter_claimed"] = np.ceil(df["MonthClaimed_num"] / 3).astype(int)

    # --- Day-of-week integers -------------------------------------------------
    df["DayOfWeek_num"] = df["DayOfWeek"].map(DAY_MAP)
    df["DayOfWeekClaimed_num"] = df["DayOfWeekClaimed"].map(DAY_MAP)

    # --- Weekend flags --------------------------------------------------------
    df["IsWeekendAccident"] = (df["DayOfWeek_num"] >= 6).astype(int)
    df["IsWeekendClaim"] = (df["DayOfWeekClaimed_num"] >= 6).astype(int)

    return df


def _add_settlement_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate settlement time as the numeric difference between
    Days_Policy_Claim and Days_Policy_Accident.

    This gives a rough proxy for how long it took from the accident to the
    claim filing (in encoded midpoint-days).

    New column: SettlementTime_days
    """
    df = df.copy()
    # Both columns were already mapped to numeric midpoints by _encode_ordinal
    df["SettlementTime_days"] = (
        df["Days_Policy_Claim"] - df["Days_Policy_Accident"]
    )
    return df


def _add_claim_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a composite *claim category* feature by combining
    VehicleCategory + BasePolicy (e.g. 'Sport-Collision').

    This mirrors the PolicyType column but as a numeric encoded feature
    that we control.

    New column: ClaimCategory  (label-encoded integer)
    """
    df = df.copy()

    # Build composite string first (before these cols get encoded)
    # If they're already encoded (ints), we just use PolicyType directly.
    if pd.api.types.is_integer_dtype(df["VehicleCategory"]):
        # Already encoded – use as-is; combine the two integer codes
        df["ClaimCategory"] = df["VehicleCategory"] * 10 + df["BasePolicy"]
    else:
        combo = df["VehicleCategory"].astype(str) + "-" + df["BasePolicy"].astype(str)
        le = LabelEncoder()
        df["ClaimCategory"] = le.fit_transform(combo)

    return df


def _add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    A few hand-crafted interaction features that may help models:

    • Deductible_per_Age       – deductible normalised by driver age
    • PastClaims_x_Supplements – interaction between history & supplements
    • MonthClaim_lag           – months between accident and claim filing
    """
    df = df.copy()

    # Deductible relative to age (older drivers may accept higher deductibles)
    df["Deductible_per_Age"] = df["Deductible"] / df["Age"].clip(lower=1)

    # Past claims × number of supplements (fraud signal?)
    df["PastClaims_x_Supplements"] = (
        df["PastNumberOfClaims"] * df["NumberOfSuppliments"]
    )

    # Rough month-lag: MonthClaimed_num - Month_num (handles year wrap)
    if "MonthClaimed_num" in df.columns and "Month_num" in df.columns:
        raw_lag = df["MonthClaimed_num"] - df["Month_num"]
        # Negative means claim crossed a calendar year → add 12
        df["MonthClaim_lag"] = raw_lag.where(raw_lag >= 0, raw_lag + 12)

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 5) PUBLIC API — build_features()
# ═══════════════════════════════════════════════════════════════════════════════

# Columns to DROP before modelling (identifiers / leaky / redundant)
_DROP_COLS: list[str] = [
    "PolicyNumber",            # unique row ID – no predictive value
    "Month",                   # replaced by Month_num
    "MonthClaimed",            # replaced by MonthClaimed_num
    "DayOfWeek",               # replaced by DayOfWeek_num
    "DayOfWeekClaimed",        # replaced by DayOfWeekClaimed_num
]

# Target column (classification)
_TARGET_CLF = "FraudFound_P"

# Regression target we engineer: SettlementTime_days
_TARGET_REG = "SettlementTime_days"


def build_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """
    Full preprocessing + feature-engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame (as returned by ``load_raw_data``).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix, all numeric, ready for modelling.
    y_dict : dict[str, pd.Series]
        Dictionary of target arrays:
            • 'fraud'           – binary classification (0/1)
            • 'settlement_time' – regression target (estimated days)
    """
    # ── Step 1: Clean anomalies ───────────────────────────────────────────
    df = _clean_anomalous_values(df)
    df = _fill_remaining_missing(df)

    # ── Step 2: Add time / seasonal features (before encoding strings) ───
    df = _add_time_features(df)

    # ── Step 3: Encode ordinal bins → numeric midpoints ──────────────────
    df = _encode_ordinal_columns(df)

    # ── Step 4: Add engineered features that need numeric ordinals ───────
    df = _add_settlement_time(df)
    df = _add_claim_category(df)

    # ── Step 5: Encode binary Yes/No columns ─────────────────────────────
    df = _encode_binary_columns(df)

    # ── Step 6: Label-encode any remaining string columns ────────────────
    df = _encode_remaining_categoricals(df)

    # ── Step 7: Interaction / derived features ───────────────────────────
    df = _add_interaction_features(df)

    # ── Step 8: Separate targets and features ────────────────────────────
    y_dict: dict[str, pd.Series] = {}

    # Classification target
    if _TARGET_CLF in df.columns:
        y_dict["fraud"] = df[_TARGET_CLF].copy()

    # Regression target
    if _TARGET_REG in df.columns:
        y_dict["settlement_time"] = df[_TARGET_REG].copy()

    # Drop targets + ID columns from feature matrix
    cols_to_drop = [c for c in _DROP_COLS + [_TARGET_CLF, _TARGET_REG]
                    if c in df.columns]
    X = df.drop(columns=cols_to_drop)

    return X, y_dict


# ═══════════════════════════════════════════════════════════════════════════════
# 6) MAIN BLOCK — quick sanity check
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Resolve the data path relative to the project root, regardless of
    # whether we run  `python src/preprocess.py`  or  `python -m src.preprocess`
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(project_root, "data", "claims_raw.csv")

    print(f"Loading data from: {csv_path}")
    raw = load_raw_data(csv_path)
    print(f"  Raw shape: {raw.shape}")

    X, y_dict = build_features(raw)

    print(f"\n{'─'*50}")
    print(f"  X (features)  : {X.shape}")
    for name, y in y_dict.items():
        print(f"  y[{name:>16s}] : {y.shape}   unique={y.nunique()}")

    print(f"\n  Feature columns ({X.shape[1]}):")
    for i, col in enumerate(X.columns, 1):
        print(f"    {i:2d}. {col}")

    print(f"\n  Any NaNs remaining in X? {X.isnull().any().any()}")
    print("✅  Preprocessing pipeline OK.")
