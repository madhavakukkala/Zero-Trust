"""
Vercel serverless entrypoint.

Vercel's @vercel/python runtime serves an ASGI application exported as ``app``.
We add the repo root to sys.path and re-export the FastAPI app (which serves the
API and the static dashboard). The served model is scikit-learn-native, so no
xgboost/lightgbm is needed at runtime and the function stays under Vercel's size
limit.
"""
import sys
from pathlib import Path

# Make the repo root importable (so `app` and `src` packages resolve).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app  # noqa: E402  (re-exported for Vercel)
