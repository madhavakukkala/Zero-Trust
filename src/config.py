"""
Central configuration for the Zero-Trust Fraud Detection project.

All paths are resolved relative to the project root so the code runs the same
way on any machine (Windows / Linux / Mac) without editing hard-coded paths.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "archive"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Raw data files (IEEE-CIS Fraud Detection dataset)
TRAIN_TRANSACTION = DATA_DIR / "train_transaction.csv"
TRAIN_IDENTITY = DATA_DIR / "train_identity.csv"
TEST_TRANSACTION = DATA_DIR / "test_transaction.csv"
TEST_IDENTITY = DATA_DIR / "test_identity.csv"

# Generated artifacts
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
FEATURE_META_PATH = MODELS_DIR / "feature_meta.json"
BENCHMARK_RESULTS = REPORTS_DIR / "benchmark_results.json"
SHAP_GLOBAL_PATH = REPORTS_DIR / "shap_global.json"

# --------------------------------------------------------------------------- #
# Pipeline parameters
# --------------------------------------------------------------------------- #
TARGET = "isFraud"
ID_COL = "TransactionID"
JOIN_KEY = "TransactionID"

# The full training file is ~590k rows / 430+ columns. For fast, laptop-friendly
# iteration we sample a stratified subset. Set SAMPLE_ROWS = None to use all data.
SAMPLE_ROWS = 60_000

# Drop columns whose share of missing values exceeds this threshold.
MISSING_THRESHOLD = 0.90

TEST_SIZE = 0.20
RANDOM_STATE = 42

# Ensure output directories exist on import. On serverless hosts (e.g. Vercel)
# the filesystem is read-only, so this is best-effort — serving reads prebuilt
# artifacts and never needs to write.
for _d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
