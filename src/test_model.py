"""
src/test_model.py
─────────────────
Smoke-test script that loads the saved models, picks random rows from the
dataset, runs predictions, and verifies the models produce sensible output.

Run with:
    python -m src.test_model           (from project root)
    python src/test_model.py           (also works)
"""

from __future__ import annotations

import os
import sys
import pickle
import textwrap

import numpy as np
import pandas as pd

# ── Make sure `src` is importable regardless of working directory ────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import load_raw_data, build_features

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

N_SAMPLES = 5                   # how many random rows to test
RANDOM_SEED = 77                # reproducible random sample

CSV_PATH = os.path.join(PROJECT_ROOT, "data", "claims_raw.csv")
CLF_PATH = os.path.join(PROJECT_ROOT, "models", "claims_classifier.pkl")
REG_PATH = os.path.join(PROJECT_ROOT, "models", "settlement_regressor.pkl")

# Human-readable columns we'll show for each row so results are interpretable.
# These are the RAW column names (before encoding).
DISPLAY_COLS = [
    "Month", "Make", "AccidentArea", "Sex", "Age",
    "Fault", "PolicyType", "VehiclePrice",
    "PoliceReportFiled", "WitnessPresent",
]

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

RULE = "─" * 72
DOUBLE = "═" * 72


def _header(title: str) -> None:
    print(f"\n{DOUBLE}")
    print(f"  {title}")
    print(DOUBLE)


def _load_pickle(path: str):
    """Load a pickled model, with a friendly error if the file is missing."""
    if not os.path.isfile(path):
        sys.exit(
            f"❌  Model not found: {path}\n"
            f"   Run  `python -m src.model_baseline`  first to train & save models."
        )
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── 1. Load the raw data ─────────────────────────────────────────────
    _header("1 · Loading raw data")
    raw = load_raw_data(CSV_PATH)
    print(f"  Loaded {len(raw):,} rows × {raw.shape[1]} columns from {CSV_PATH}")

    # ── 2. Sample N_SAMPLES random rows ──────────────────────────────────
    #    We keep the original (un-encoded) rows for display, and also note
    #    their indices so we can grab the same rows after preprocessing.
    _header(f"2 · Sampling {N_SAMPLES} random rows  (seed={RANDOM_SEED})")
    sample_idx = raw.sample(n=N_SAMPLES, random_state=RANDOM_SEED).index
    raw_sample = raw.loc[sample_idx]

    display_cols_present = [c for c in DISPLAY_COLS if c in raw.columns]
    print(raw_sample[display_cols_present].to_string())

    # ── 3. Preprocess the FULL dataset, then slice out our sample ────────
    #    We preprocess everything (not just the sample) so that label-
    #    encoders see all categories and produce identical codes as training.
    _header("3 · Preprocessing (same pipeline as training)")
    X_all, y_dict = build_features(raw)

    X_sample = X_all.loc[sample_idx]
    y_fraud_sample = y_dict["fraud"].loc[sample_idx]
    y_settle_sample = y_dict["settlement_time"].loc[sample_idx]

    print(f"  Feature matrix for sample: {X_sample.shape}")
    print(f"  Any NaNs? {X_sample.isnull().any().any()}")

    # ── 4. Load the saved models ─────────────────────────────────────────
    _header("4 · Loading saved models")
    clf = _load_pickle(CLF_PATH)
    reg = _load_pickle(REG_PATH)

    clf_type = type(clf.named_steps.get("clf", clf)).__name__
    reg_type = type(reg.named_steps.get("reg", reg)).__name__

    print(f"  Classifier : {clf_type}  ← {CLF_PATH}")
    print(f"  Regressor  : {reg_type}  ← {REG_PATH}")

    # ── 5. Predict ───────────────────────────────────────────────────────
    _header("5 · Predictions")

    clf_preds = clf.predict(X_sample)
    clf_probas = clf.predict_proba(X_sample)[:, 1]   # P(fraud)
    reg_preds = reg.predict(X_sample)

    # Print a detailed card for each row
    for i, idx in enumerate(sample_idx):
        print(f"\n{RULE}")
        print(f"  Row {i+1}  (index={idx})")
        print(RULE)

        # Show key original (human-readable) columns
        row_raw = raw.loc[idx]
        for col in display_cols_present:
            print(f"    {col:22s}: {row_raw[col]}")

        print()

        # Classification result
        true_fraud = int(y_fraud_sample.loc[idx])
        pred_fraud = int(clf_preds[i])
        prob_fraud = clf_probas[i] * 100
        match_clf = "✅" if true_fraud == pred_fraud else "❌"

        print(f"    {'FRAUD DETECTION':22s}:  true={true_fraud}  pred={pred_fraud}  "
              f"P(fraud)={prob_fraud:5.1f}%  {match_clf}")

        # Regression result
        true_settle = y_settle_sample.loc[idx]
        pred_settle = reg_preds[i]
        settle_err = abs(pred_settle - true_settle)

        print(f"    {'SETTLEMENT TIME':22s}:  true={true_settle:6.1f} days  "
              f"pred={pred_settle:6.1f} days  "
              f"|err|={settle_err:.2f}")

    # ── 6. Sanity-check summary ──────────────────────────────────────────
    _header("6 · Sanity-Check Summary")

    # --- Classification checks ------------------------------------------------
    unique_preds = len(set(clf_preds))
    clf_correct = sum(1 for t, p in zip(y_fraud_sample, clf_preds) if t == p)
    clf_acc = clf_correct / N_SAMPLES * 100

    print(f"  Classification ({clf_type}):")
    print(f"    Unique predictions : {unique_preds}  (out of {N_SAMPLES} rows)")
    print(f"    Correct            : {clf_correct}/{N_SAMPLES}  ({clf_acc:.0f}%)")

    if unique_preds == 1 and N_SAMPLES > 1:
        # All-same prediction is common with imbalanced data; warn but don't fail
        print(f"    ⚠  All predictions are the same ({clf_preds[0]}).  "
              f"With 6% fraud prevalence this can happen on small samples.")
    else:
        print(f"    ✅  Predictions are varied — model is discriminating.")

    # --- Regression checks ----------------------------------------------------
    reg_errors = np.abs(reg_preds - y_settle_sample.values)
    mean_err = reg_errors.mean()

    print(f"\n  Regression ({reg_type}):")
    print(f"    Mean |error|       : {mean_err:.4f} days")
    print(f"    Max  |error|       : {reg_errors.max():.4f} days")

    if mean_err < 5.0:
        print(f"    ✅  Mean error < 5 days — model looks reasonable.")
    else:
        print(f"    ⚠  Mean error ≥ 5 days — regression may need improvement.")

    # --- Overall verdict ------------------------------------------------------
    issues: list[str] = []
    if unique_preds == 1 and N_SAMPLES > 2:
        issues.append("classifier predicted the same class for every row")
    if mean_err >= 10.0:
        issues.append(f"regression mean error is high ({mean_err:.1f} days)")

    print(f"\n{RULE}")
    if not issues:
        print("  🎉  PASS — Both models loaded, ran, and produced plausible output.")
    else:
        print("  ⚠️  WARN — Models ran, but with caveats:")
        for issue in issues:
            print(f"       • {issue}")
    print(RULE)
    print()


if __name__ == "__main__":
    main()
