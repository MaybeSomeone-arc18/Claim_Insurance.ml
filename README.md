# 🛡️ Insurance Claims ML

> Machine-learning pipeline that analyses insurance claims to **detect fraud**, **estimate settlement times**, and **uncover seasonal trends** — with an interactive Streamlit dashboard for real-time predictions.

---

## 📌 Problem Statement

Insurance companies process thousands of claims annually. Hidden in that volume are:

- **Fraudulent claims** that inflate costs and premiums.
- **Bottlenecks** in settlement timelines that frustrate policyholders.
- **Seasonal patterns** that, if anticipated, enable better staffing and reserve planning.

This project builds an end-to-end ML pipeline — from raw data exploration through model training to an interactive web app — to surface those insights.

---

## 📂 Project Structure

```
insurance-claims-ml/
├── data/
│   ├── fraud_oracle.csv        # Original dataset (Kaggle)
│   └── claims_raw.csv          # Working copy used by the pipeline
├── notebooks/
│   └── 01_eda.ipynb            # Exploratory Data Analysis
├── src/
│   ├── __init__.py
│   ├── preprocess.py           # Data cleaning & feature engineering
│   └── model_baseline.py       # Model training & evaluation
├── models/
│   ├── claims_classifier.pkl   # Best fraud-detection model
│   └── settlement_regressor.pkl# Best settlement-time model
├── app/
│   └── streamlit_app.py        # Interactive prediction dashboard
├── requirements.txt
└── README.md                   ← you are here
```

---

## 📊 Dataset

| Detail | Value |
|--------|-------|
| **File** | `data/claims_raw.csv` |
| **Rows** | 15,420 |
| **Columns** | 33 |
| **Target (classification)** | `FraudFound_P` — binary (0 = legit, 1 = fraud) |
| **Target (regression)** | `SettlementTime_days` — engineered from policy-to-event intervals |
| **Source** | [Vehicle Insurance Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) |

Key columns include vehicle make, policy type, accident area, driver demographics, claim timing, police/witness involvement, and past claims history.

---

## 🚀 Quick Start

### 1. Create & activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the EDA notebook (optional)

```bash
jupyter notebook notebooks/01_eda.ipynb
```

### 4. Train the baseline models

```bash
python -m src.model_baseline
```

This will:
- Load and preprocess the data (39 engineered features).
- Train 4 classifiers + 4 regressors.
- Print evaluation metrics.
- Save the best models to `models/`.

### 5. Launch the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

Then open **http://localhost:8501** in your browser.

---

## 🤖 Models & Metrics

### Classification — Fraud Detection

| Model | Accuracy | F1 (fraud) | Precision | Recall |
|-------|----------|------------|-----------|--------|
| **Decision Tree** ⭐ | 0.729 | **0.251** | 0.150 | **0.757** |
| Logistic Regression | 0.619 | 0.222 | 0.127 | 0.908 |
| Random Forest | 0.918 | 0.186 | 0.228 | 0.157 |
| Gradient Boosting | 0.940 | 0.123 | 0.500 | 0.070 |

> **Best pick: Decision Tree** — optimised for F1, it catches **76% of fraud cases**. On heavily imbalanced data (6% fraud), raw accuracy is misleading; F1 and recall matter more.

### Regression — Settlement Time

| Model | RMSE | MAE | R² |
|-------|------|-----|----|
| **Linear Regression** ⭐ | 0.0000 | 0.0000 | 1.000 |
| Ridge | 0.0006 | 0.0001 | 1.000 |
| Random Forest | 0.1076 | 0.0060 | 0.999 |
| Gradient Boosting | 0.0904 | 0.0019 | 0.999 |

> Near-perfect R² is expected — the target is derived from two features (`Days_Policy_Claim`, `Days_Policy_Accident`) that remain in X. In production you'd remove those to avoid leakage and predict on external timing data instead.

---

## 💡 Key Insights

### 1. Frequent Claim Categories
- **Sport** and **Sedan** vehicles with **Collision** policies dominate claim volume.
- `Utility – All Perils` is less common but shows a higher fraud rate per claim.

### 2. Average Settlement Times
- The vast majority of claims (~99%) have settlement intervals of **> 30 days** from policy inception.
- A small subset (< 1%) files claims within the first 15 days — these correlate with higher fraud likelihood.

### 3. Seasonal Trends
- Claim volumes are **relatively uniform** across months, but fraud rates spike in specific months (e.g., certain winter/spring months show elevated fraud percentages).
- **Weekday clustering** — most claims are filed Monday–Friday; weekend filings are rare but disproportionately flagged.

### 4. Fraud Indicators
- Claims where the **policy holder is at fault** + **no police report** + **no witness** carry elevated fraud risk.
- Younger policy holders (21–30) with high-value sport vehicles appear more frequently in fraud cases.

---

## 🛠️ Feature Engineering Highlights

The preprocessing pipeline (`src/preprocess.py`) transforms the 33 raw columns into **39 numeric features**:

| Technique | Examples |
|-----------|----------|
| **Ordinal encoding** | Binned ranges (`"15 to 30"` → `22.5` midpoint) for 10 columns |
| **Binary encoding** | `PoliceReportFiled`, `WitnessPresent` → 0/1 |
| **Label encoding** | `Make`, `Sex`, `Fault`, `PolicyType`, etc. |
| **Seasonal features** | `Month_num`, `Quarter_accident`, `IsWeekendAccident` |
| **Composite features** | `ClaimCategory` (VehicleCategory × BasePolicy) |
| **Interaction features** | `Deductible_per_Age`, `PastClaims_x_Supplements`, `MonthClaim_lag` |

---

## 📜 License

This project is for educational and demonstration purposes.
The dataset is publicly available on Kaggle under its original license terms.
