"""
src/model_baseline.py
─────────────────────
Baseline modelling script for the insurance-claims project.

What it does
────────────
1. Loads & preprocesses the data via src.preprocess.
2. Trains **classification** models  → predict fraud (FraudFound_P).
3. Trains **regression** models      → predict settlement time (days).
4. Evaluates each model and picks the best per task.
5. Persists the winners to  models/*.pkl.

Run with:
    python -m src.model_baseline          (from project root)
    python src/model_baseline.py          (also works)
"""

from __future__ import annotations

import os
import sys
import time
import pickle
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# ── scikit-learn imports ──────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

# Regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)

# Metrics
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

# Our own preprocessing pipeline
from src.preprocess import load_raw_data, build_features

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20          # 80/20 train-test split

# Where to save trained models
MODEL_DIR: str = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
)
CLF_PATH: str = os.path.join(MODEL_DIR, "claims_classifier.pkl")
REG_PATH: str = os.path.join(MODEL_DIR, "settlement_regressor.pkl")


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS — pretty printing
# ═══════════════════════════════════════════════════════════════════════════════

RULE = "─" * 60


def _header(title: str) -> None:
    """Print a section header."""
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}")


def _sub(title: str) -> None:
    """Print a sub-section header."""
    print(f"\n{RULE}")
    print(f"  {title}")
    print(RULE)


# ═══════════════════════════════════════════════════════════════════════════════
# RESULT DATA CLASSES
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ClfResult:
    """Stores evaluation results for a single classification model."""
    name: str
    accuracy: float
    f1: float
    precision: float
    recall: float
    train_time: float
    model: Any                # the fitted pipeline / estimator

    def summary_line(self) -> str:
        return (
            f"  {self.name:<30s}  "
            f"Acc={self.accuracy:.4f}  "
            f"F1={self.f1:.4f}  "
            f"Prec={self.precision:.4f}  "
            f"Rec={self.recall:.4f}  "
            f"({self.train_time:.1f}s)"
        )


@dataclass
class RegResult:
    """Stores evaluation results for a single regression model."""
    name: str
    rmse: float
    mae: float
    r2: float
    train_time: float
    model: Any

    def summary_line(self) -> str:
        return (
            f"  {self.name:<30s}  "
            f"RMSE={self.rmse:.4f}  "
            f"MAE={self.mae:.4f}  "
            f"R²={self.r2:.4f}  "
            f"({self.train_time:.1f}s)"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

def _get_classifiers() -> list[tuple[str, Pipeline]]:
    """
    Return a list of (name, pipeline) tuples for classification.

    Each pipeline includes:
      • StandardScaler — centres & scales features (helps Logistic Reg).
      • The classifier itself.

    We use class_weight='balanced' where available to combat the heavy
    class imbalance (~6 % fraud).
    """
    return [
        (
            "LogisticRegression",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )),
            ]),
        ),
        (
            "DecisionTree",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", DecisionTreeClassifier(
                    max_depth=10,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )),
            ]),
        ),
        (
            "RandomForest",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(
                    n_estimators=200,
                    max_depth=15,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                )),
            ]),
        ),
        (
            "GradientBoosting",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=RANDOM_STATE,
                )),
            ]),
        ),
    ]


def train_classifiers(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> list[ClfResult]:
    """
    Train all candidate classifiers, evaluate on the test set, and
    return a list of ClfResult objects sorted by F1 (descending).
    """
    results: list[ClfResult] = []

    for name, pipe in _get_classifiers():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0

        y_pred = pipe.predict(X_test)

        res = ClfResult(
            name=name,
            accuracy=accuracy_score(y_test, y_pred),
            # Use 'binary' averaging because FraudFound_P is 0/1
            f1=f1_score(y_test, y_pred, average="binary", zero_division=0),
            precision=precision_score(y_test, y_pred, average="binary", zero_division=0),
            recall=recall_score(y_test, y_pred, average="binary", zero_division=0),
            train_time=elapsed,
            model=pipe,
        )
        results.append(res)

    # Sort by F1 (most important metric for imbalanced fraud detection)
    results.sort(key=lambda r: r.f1, reverse=True)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# REGRESSION
# ═══════════════════════════════════════════════════════════════════════════════

def _get_regressors() -> list[tuple[str, Pipeline]]:
    """Return a list of (name, pipeline) tuples for regression."""
    return [
        (
            "LinearRegression",
            Pipeline([
                ("scaler", StandardScaler()),
                ("reg", LinearRegression()),
            ]),
        ),
        (
            "Ridge",
            Pipeline([
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
            ]),
        ),
        (
            "RandomForest_Reg",
            Pipeline([
                ("scaler", StandardScaler()),
                ("reg", RandomForestRegressor(
                    n_estimators=200,
                    max_depth=15,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                )),
            ]),
        ),
        (
            "GradientBoosting_Reg",
            Pipeline([
                ("scaler", StandardScaler()),
                ("reg", GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=RANDOM_STATE,
                )),
            ]),
        ),
    ]


def train_regressors(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> list[RegResult]:
    """
    Train all candidate regressors, evaluate on the test set, and
    return a list of RegResult objects sorted by RMSE (ascending = best first).
    """
    results: list[RegResult] = []

    for name, pipe in _get_regressors():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0

        y_pred = pipe.predict(X_test)

        res = RegResult(
            name=name,
            rmse=np.sqrt(mean_squared_error(y_test, y_pred)),
            mae=mean_absolute_error(y_test, y_pred),
            r2=r2_score(y_test, y_pred),
            train_time=elapsed,
            model=pipe,
        )
        results.append(res)

    # Sort by RMSE ascending (lower is better)
    results.sort(key=lambda r: r.rmse)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# PERSISTENCE
# ═══════════════════════════════════════════════════════════════════════════════

def save_model(model: Any, path: str) -> None:
    """Pickle a model to disk, creating parent dirs if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    # Report file size for sanity
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"  💾  Saved → {path}  ({size_mb:.2f} MB)")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── 1. Load & preprocess ─────────────────────────────────────────────
    _header("1 · Loading & Preprocessing Data")

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(project_root, "data", "claims_raw.csv")

    raw = load_raw_data(csv_path)
    X, y_dict = build_features(raw)

    print(f"  Raw rows      : {len(raw):,}")
    print(f"  Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")
    for k, v in y_dict.items():
        print(f"  Target '{k}': {v.shape[0]:,} values, {v.nunique()} unique")

    # ── 2. Train / test split ────────────────────────────────────────────
    #    We use the *fraud* target for stratification so that both splits
    #    preserve the ~6 % minority class ratio.
    _header("2 · Train / Test Split")

    y_fraud = y_dict["fraud"]
    X_train, X_test, y_train_fraud, y_test_fraud = train_test_split(
        X, y_fraud,
        test_size=TEST_SIZE,
        stratify=y_fraud,
        random_state=RANDOM_STATE,
    )
    print(f"  Train : {X_train.shape[0]:,}  (fraud={y_train_fraud.mean()*100:.1f}%)")
    print(f"  Test  : {X_test.shape[0]:,}  (fraud={y_test_fraud.mean()*100:.1f}%)")

    # Also align the settlement target to the same split indices
    y_settle = y_dict.get("settlement_time")
    if y_settle is not None:
        y_train_settle = y_settle.loc[X_train.index]
        y_test_settle = y_settle.loc[X_test.index]

    # ── 3. Classification — Fraud detection ──────────────────────────────
    _header("3 · Classification — Fraud Detection (FraudFound_P)")

    clf_results = train_classifiers(
        X_train, X_test, y_train_fraud, y_test_fraud,
    )

    print("\n  Model Comparison (sorted by F1 ↓):\n")
    for r in clf_results:
        print(r.summary_line())

    best_clf = clf_results[0]

    _sub(f"Best Classifier → {best_clf.name}")
    print(classification_report(
        y_test_fraud,
        best_clf.model.predict(X_test),
        target_names=["Not Fraud", "Fraud"],
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test_fraud, best_clf.model.predict(X_test))
    print("  Confusion Matrix:")
    print(f"                  Predicted")
    print(f"                  NF    F")
    print(f"  Actual NF    {cm[0,0]:5d} {cm[0,1]:5d}")
    print(f"  Actual  F    {cm[1,0]:5d} {cm[1,1]:5d}")

    # ── 4. Regression — Settlement time ──────────────────────────────────
    reg_results: list[RegResult] | None = None

    if y_settle is not None:
        _header("4 · Regression — Settlement Time (days)")

        reg_results = train_regressors(
            X_train, X_test, y_train_settle, y_test_settle,
        )

        print("\n  Model Comparison (sorted by RMSE ↑):\n")
        for r in reg_results:
            print(r.summary_line())

        best_reg = reg_results[0]
        _sub(f"Best Regressor → {best_reg.name}")
        print(f"  RMSE : {best_reg.rmse:.4f}")
        print(f"  MAE  : {best_reg.mae:.4f}")
        print(f"  R²   : {best_reg.r2:.4f}")
    else:
        print("\n  ⚠  No settlement_time target — skipping regression.\n")

    # ── 5. Save models ───────────────────────────────────────────────────
    _header("5 · Saving Models")

    save_model(best_clf.model, CLF_PATH)

    if reg_results:
        save_model(reg_results[0].model, REG_PATH)

    # ── 6. Final summary ─────────────────────────────────────────────────
    _header("✅  Summary")

    print(f"""
  Dataset          : {len(raw):,} claims  →  {X.shape[1]} features
  Train / Test     : {X_train.shape[0]:,} / {X_test.shape[0]:,}

  CLASSIFICATION  (fraud detection)
    Best model     : {best_clf.name}
    Accuracy       : {best_clf.accuracy:.4f}
    F1 (fraud)     : {best_clf.f1:.4f}
    Precision      : {best_clf.precision:.4f}
    Recall         : {best_clf.recall:.4f}
    Saved to       : {CLF_PATH}""")

    if reg_results:
        br = reg_results[0]
        print(f"""
  REGRESSION  (settlement time)
    Best model     : {br.name}
    RMSE           : {br.rmse:.4f}
    MAE            : {br.mae:.4f}
    R²             : {br.r2:.4f}
    Saved to       : {REG_PATH}""")

    print()


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
