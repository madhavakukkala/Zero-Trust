"""
Inference service used by the web API.

Loads the trained pipeline + feature metadata once, then scores individual
transactions. A handful of human-readable fields are accepted from the caller;
every other model feature is filled from the training-set defaults so the model
always receives a complete, correctly-typed feature row.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from . import config
from .explain import explain_instance

# Decision threshold on the fraud probability. Fraud data is highly imbalanced,
# so a threshold below 0.5 favours Recall (catching fraud) per the report.
DECISION_THRESHOLD = 0.30

# Human-readable labels for the model's most important raw columns. Anything not
# listed is shown with a lightly cleaned-up version of its column code.
FIELD_LABELS = {
    "TransactionAmt": "Transaction amount",
    "TransactionDT": "Transaction time offset",
    "ProductCD": "Product code",
    "card1": "Card id 1", "card2": "Card id 2", "card3": "Card id 3",
    "card4": "Card network", "card5": "Card id 5", "card6": "Card type",
    "P_emaildomain": "Purchaser email domain",
    "R_emaildomain": "Recipient email domain",
    "DeviceType": "Device type", "DeviceInfo": "Device",
    "addr1": "Billing region", "addr2": "Billing country",
    "dist1": "Distance metric 1", "dist2": "Distance metric 2",
}


def _humanize(base: str, delta: float, row, meta) -> dict:
    """Turn a raw feature + its occlusion delta into a plain-language reason."""
    label = FIELD_LABELS.get(base, base.replace("_", " "))

    if base in set(meta["categorical_columns"]):
        val = row.iloc[0].get(base)
        reason = f'{label} is "{val}"' if val not in (None, "") else label
    elif base in set(meta["numeric_columns"]):
        raw = row.iloc[0].get(base)
        try:
            val = float(raw)
            reason = f"{label} = {val:,.2f}".rstrip("0").rstrip(".") if val == val else label
        except (TypeError, ValueError):
            reason = label
    else:
        reason = label

    up = delta > 0
    return {
        "reason": reason,
        "direction": "increases risk" if up else "reduces risk",
        "impact": round(abs(float(delta)), 4),
        "up": up,
    }


@lru_cache(maxsize=1)
def load_artifacts():
    """Load and cache (pipeline, feature_meta)."""
    pipe = joblib.load(config.BEST_MODEL_PATH)
    with open(config.FEATURE_META_PATH) as f:
        meta = json.load(f)
    return pipe, meta


def _build_row(user_input: dict, meta: dict) -> pd.DataFrame:
    """Create a single-row DataFrame with every training column populated."""
    row = dict(meta["defaults"])          # start from defaults
    num_cols = set(meta["numeric_columns"])

    for k, v in (user_input or {}).items():
        if k not in row or v in (None, ""):
            continue
        if k in num_cols:
            try:
                row[k] = float(v)
            except (TypeError, ValueError):
                continue
        else:
            row[k] = str(v)

    return pd.DataFrame([row], columns=meta["all_columns"])


def score(user_input: dict) -> dict:
    """Score a transaction and return risk + Zero-Trust decision + XAI reasons."""
    pipe, meta = load_artifacts()
    row = _build_row(user_input, meta)

    prob = float(pipe.predict_proba(row)[0, 1])
    is_fraud = prob >= DECISION_THRESHOLD
    trust_score = round((1.0 - prob) * 100, 1)

    if prob >= 0.60:
        band, action = "HIGH", "Block & step-up authentication"
    elif prob >= DECISION_THRESHOLD:
        band, action = "MEDIUM", "Challenge (OTP / biometric re-verification)"
    else:
        band, action = "LOW", "Allow"

    try:
        raw_reasons = explain_instance(pipe, row, meta, top_n=6)
        reasons = [_humanize(r["feature"], r["delta"], row, meta)
                   for r in raw_reasons]
        if not reasons:
            reasons = [{"reason": "No strong risk signals — consistent with a "
                        "typical transaction.", "direction": "reduces risk",
                        "impact": 0.0, "up": False}]
    except Exception as exc:                       # never fail a prediction
        reasons = [{"reason": "Explanation unavailable", "direction": str(exc)[:80],
                    "impact": 0, "up": False}]

    return {
        "fraud_probability": round(prob, 4),
        "is_fraud": bool(is_fraud),
        "trust_score": trust_score,
        "risk_band": band,
        "recommended_action": action,
        "threshold": DECISION_THRESHOLD,
        "model": meta.get("best_model", "model"),
        "explanation": reasons,
    }


if __name__ == "__main__":
    demo = {"TransactionAmt": 950.0, "ProductCD": "C", "card4": "visa",
            "card6": "credit", "P_emaildomain": "gmail.com",
            "DeviceType": "mobile"}
    print(json.dumps(score(demo), indent=2))
