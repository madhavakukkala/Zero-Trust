"""
Explainable AI (XAI) layer — Section 6 of the report.

Lightweight, dependency-free explanations that need only the fitted pipeline's
``predict_proba`` (scikit-learn) — no SHAP / xgboost at runtime, so the service
fits serverless size limits.

* :func:`explain_instance`    - per-transaction reasons via *occlusion*: reset
                                one candidate feature to its dataset-typical
                                default and measure how the fraud probability
                                moves. This is a faithful, model-agnostic local
                                explanation (a simplified LIME).
* :func:`build_global_report` - global feature importance via permutation
                                importance over the raw columns.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config


def explain_instance(pipe, raw_row: pd.DataFrame, meta: dict, top_n: int = 6) -> list[dict]:
    """Return the features that move this prediction most, vs a typical transaction."""
    candidates = [c for c in meta.get("explain_candidates", meta.get("key_fields", []))
                  if c in raw_row.columns]
    if not candidates:
        return []

    base_prob = float(pipe.predict_proba(raw_row)[0, 1])
    defaults = meta["defaults"]

    # One batch row per candidate, each resetting that single feature to default.
    batch = pd.concat([raw_row] * len(candidates), ignore_index=True)
    for i, col in enumerate(candidates):
        batch.at[i, col] = defaults.get(col)

    probs = pipe.predict_proba(batch)[:, 1]
    deltas = base_prob - probs          # > 0 => feature pushed risk UP vs default

    order = np.argsort(np.abs(deltas))[::-1]
    out = []
    for i in order:
        if abs(deltas[i]) < 1e-4:       # feature at its typical value -> no signal
            continue
        out.append({"feature": candidates[i], "delta": round(float(deltas[i]), 4)})
        if len(out) >= top_n:
            break
    return out


def build_global_report(sample_rows: int = 3000) -> dict:
    """Recompute global permutation importance from the saved model."""
    from sklearn.inspection import permutation_importance
    from .data_loader import load_raw, split_features_target

    pipe = joblib.load(config.BEST_MODEL_PATH)
    df = load_raw(sample_rows=sample_rows)
    X, y, _ = split_features_target(df)
    with open(config.FEATURE_META_PATH) as f:
        cols = json.load(f)["all_columns"]
    X = X.reindex(columns=cols)

    r = permutation_importance(
        pipe, X, y, scoring="roc_auc", n_repeats=3,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    order = np.argsort(r.importances_mean)[::-1]
    ranked = [{"feature": X.columns[i], "importance": round(float(r.importances_mean[i]), 6)}
              for i in order if r.importances_mean[i] > 0][:25]
    out = {"model": type(pipe.named_steps["model"]).__name__, "top_features": ranked}

    with open(config.SHAP_GLOBAL_PATH, "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(build_global_report(), indent=2)[:800])
