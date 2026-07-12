"""
Train and benchmark fraud-detection models on the IEEE-CIS dataset.

This script implements the practical, data-backed portion of the project report
(Section 5, "Model Benchmarking & Analysis"). It benchmarks a set of shallow,
ensemble and boosting classifiers and persists:

    models/best_model.joblib     - full sklearn Pipeline (preprocess + model)
    models/feature_meta.json     - raw schema + defaults for the web API
    reports/benchmark_results.json - metrics table for the dashboard

Run:  python -m src.train
"""
from __future__ import annotations

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from . import config
from .data_loader import load_raw, split_features_target
from .preprocess import build_preprocessor, get_column_types

warnings.filterwarnings("ignore")

# Models that pickle with **scikit-learn only** (no xgboost / lightgbm shared
# libs). The deployed/served artifact is chosen from these so the runtime stays
# small enough for serverless hosting (e.g. Vercel's 250 MB function limit).
SERVING_SAFE = {"LogisticRegression", "AdaBoost", "RandomForest", "HistGradientBoost"}


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #
def build_models(scale_pos_weight: float) -> dict:
    """Return the dictionary of classifiers to benchmark.

    Each maps onto a model class discussed in the report:
      Logistic Regression -> shallow / interpretable baseline
      AdaBoost, RandomForest -> ensemble
      HistGradientBoost -> sklearn-native gradient boosting (serverless-friendly)
      XGBoost, LightGBM -> gradient boosting (top performers on tabular data)
    """
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=1, class_weight="balanced",
                random_state=config.RANDOM_STATE),
            n_estimators=100, learning_rate=0.5,
            random_state=config.RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=None, class_weight="balanced",
            n_jobs=-1, random_state=config.RANDOM_STATE,
        ),
        "HistGradientBoost": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=None, max_leaf_nodes=31,
            l2_regularization=1.0, class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, class_weight="balanced",
            random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
    }


def evaluate(name, model, X_test, y_test, train_seconds) -> dict:
    """Compute the metric row used by the report table and the dashboard."""
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred)

    metrics = {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
        "train_seconds": round(train_seconds, 2),
        "confusion_matrix": cm.tolist(),
    }
    print(f"  {name:<20} AUC={metrics['roc_auc']:.4f} "
          f"Recall={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
          f"({train_seconds:.1f}s)")
    return metrics


def build_feature_meta(X: pd.DataFrame) -> dict:
    """Schema + per-column defaults so the API can score partial input."""
    num_cols, cat_cols = get_column_types(X)

    defaults = {}
    for c in num_cols:
        defaults[c] = float(X[c].median()) if not np.isnan(X[c].median()) else 0.0
    for c in cat_cols:
        mode = X[c].mode(dropna=True)
        defaults[c] = str(mode.iloc[0]) if len(mode) else "missing"

    # Human-facing fields surfaced on the website (if present in the data).
    preferred = [
        "TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain",
        "R_emaildomain", "DeviceType", "addr1", "dist1", "C1", "C13", "D1",
    ]
    key_fields = [c for c in preferred if c in X.columns]

    # Candidate values for categorical key-fields (for dropdowns on the site).
    choices = {}
    for c in key_fields:
        if c in cat_cols:
            top = X[c].value_counts(dropna=True).head(12).index.tolist()
            choices[c] = [str(v) for v in top]

    return {
        "all_columns": X.columns.tolist(),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "defaults": defaults,
        "key_fields": key_fields,
        "categorical_choices": choices,
    }


def global_importance(pipe, X_val, y_val, top_n: int = 25, sample: int = 3000):
    """Permutation importance over **raw** columns (interpretable, model-agnostic).

    Operating on the full pipeline permutes raw inputs, so the ranking is in
    terms of original columns (TransactionAmt, card…) rather than one-hot codes.
    """
    if len(X_val) > sample:
        X_val = X_val.iloc[:sample]
        y_val = y_val.iloc[:sample]
    print(f"[train] permutation importance on {len(X_val):,} rows ...")
    r = permutation_importance(
        pipe, X_val, y_val, scoring="roc_auc", n_repeats=3,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    order = np.argsort(r.importances_mean)[::-1]
    cols = list(X_val.columns)
    ranked = [(cols[i], float(r.importances_mean[i])) for i in order
              if r.importances_mean[i] > 0][:top_n]
    return ranked


def main():
    t0 = time.time()
    df = load_raw()
    X, y, dropped = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y,
        random_state=config.RANDOM_STATE,
    )

    pos, neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    scale_pos_weight = neg / max(pos, 1)
    print(f"[train] class balance neg/pos = {scale_pos_weight:.2f} "
          f"(fraud rate {y.mean():.3%})")

    preprocessor = build_preprocessor(X_train)
    models = build_models(scale_pos_weight)

    results, fitted = [], {}
    print("[train] fitting models ...")
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        t = time.time()
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t
        results.append(evaluate(name, pipe, X_test, y_test, elapsed))
        fitted[name] = pipe

    results.sort(key=lambda r: r["roc_auc"], reverse=True)
    best_overall = results[0]["model"]

    # The SERVED model is the best scikit-learn-native one (serverless-safe),
    # so the runtime needs no xgboost / lightgbm shared libraries.
    served = next(r["model"] for r in results if r["model"] in SERVING_SAFE)
    served_pipe = fitted[served]
    print(f"[train] best overall: {best_overall} (AUC={results[0]['roc_auc']:.4f}) | "
          f"served: {served}")

    # --- global importance + explanation candidates (raw columns) ----------- #
    ranked = global_importance(served_pipe, X_test, y_test)
    imp_features = [f for f, _ in ranked]
    with open(config.SHAP_GLOBAL_PATH, "w") as f:
        json.dump({"model": served,
                   "top_features": [{"feature": ft, "importance": round(v, 6)}
                                    for ft, v in ranked]}, f, indent=2)

    # --- persist artifacts -------------------------------------------------- #
    joblib.dump(served_pipe, config.BEST_MODEL_PATH)

    feature_meta = build_feature_meta(X_train)
    feature_meta["best_model"] = served
    feature_meta["best_overall"] = best_overall
    feature_meta["dropped_columns"] = dropped
    # Raw columns the per-transaction explainer probes (key fields + top drivers).
    candidates = list(dict.fromkeys(feature_meta["key_fields"] + imp_features))
    feature_meta["explain_candidates"] = candidates[:18]
    with open(config.FEATURE_META_PATH, "w") as f:
        json.dump(feature_meta, f, indent=2)

    payload = {
        "results": results,
        "best_model": best_overall,
        "served_model": served,
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "fraud_rate": round(float(y.mean()), 4),
        "sample_rows": config.SAMPLE_ROWS,
    }
    with open(config.BENCHMARK_RESULTS, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[train] artifacts written to {config.MODELS_DIR}")
    print(f"[train] done in {time.time() - t0:.1f}s")
    return payload


if __name__ == "__main__":
    main()
