# Zero-Trust Fraud Detection — The Security Trinity

A multimodal Zero-Trust framework for mobile-banking fraud detection, built on
the **IEEE-CIS Fraud Detection** dataset. The project benchmarks several machine
learning models, wraps the best one in an **Explainable-AI (SHAP)** layer, and
serves everything through a **FastAPI web dashboard** that implements the
report's "Security Trinity" (Confidentiality · Continuous Authentication ·
Device Trust).

> This is the practical, runnable implementation of the concepts in
> `mini Project Report.docx`. See [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md)
> for the full technical write-up and how each section of the report maps to code.

---

## What it does

| Layer | Implementation |
|-------|----------------|
| **Data** | Merges `train_transaction` + `train_identity`, reduces memory, drops >90%-missing columns, stratified sampling |
| **Preprocessing** | Median/most-frequent imputation, scaling, one-hot encoding (`ColumnTransformer`) |
| **Models** | LogReg, AdaBoost, Random Forest, **HistGradientBoost** (served), XGBoost, LightGBM — benchmarked by ROC-AUC / Recall |
| **Explainability** | scikit-learn-only XAI: permutation importance (global) + occlusion reasons (per-transaction) |
| **Web app** | FastAPI backend + dashboard: live risk scoring, benchmark table, importance chart |

---

## Quick start

The trained model is already committed, so you can run the app immediately with
just the lean runtime deps:

```bash
pip install -r requirements.txt      # runtime only (scikit-learn, FastAPI…)
python run.py serve                   # → http://127.0.0.1:8000
```

### Retraining (optional)

Needs the training extras (xgboost / lightgbm for the benchmark):

```bash
pip install -r requirements-dev.txt   # runtime + training libs
python run.py train                    # benchmark + save served model
python run.py explain                  # global permutation-importance report
```

> `python run.py all` runs train → explain → serve. The IEEE-CIS CSVs must be in
> `archive/` to retrain (already present here). A full run takes ~3–4 min on the
> default 60k-row sample.

**Note:** XGBoost wins the benchmark, but the *served* model is a scikit-learn
`HistGradientBoostingClassifier` (near-identical AUC, best recall) so the runtime
needs no xgboost — keeping it deployable to serverless hosts like Vercel.

---

## Project layout

```
Sivasaiproject/
├── archive/                 # IEEE-CIS dataset (CSV)
├── src/
│   ├── config.py            # paths + parameters (sample size, threshold…)
│   ├── data_loader.py       # merge / sample / memory-reduce / drop-missing
│   ├── preprocess.py        # ColumnTransformer pipeline
│   ├── train.py             # train + benchmark all models, save artifacts
│   ├── explain.py           # SHAP global + per-instance explanations
│   └── predict.py           # inference service used by the API
├── app/
│   ├── main.py              # FastAPI backend
│   └── static/              # index.html, style.css, app.js (dashboard)
├── api/index.py             # Vercel serverless entrypoint (ASGI)
├── models/                  # committed: best_model.joblib, feature_meta.json
├── reports/                 # committed: benchmark_results.json, shap_global.json
├── docs/DOCUMENTATION.md    # full technical documentation
├── run.py                   # CLI: train | explain | serve | all
├── vercel.json              # Vercel serverless config
├── Dockerfile               # container image (Render/Railway/Cloud Run)
├── render.yaml / Procfile   # container-host deploy configs
├── requirements.txt         # lean runtime deps (Vercel + Docker install this)
└── requirements-dev.txt     # runtime + training libs (xgboost, lightgbm)
```

---

## Configuration

Edit `src/config.py`:

- `SAMPLE_ROWS` — rows to sample for training (`None` = full ~590k dataset).
- `MISSING_THRESHOLD` — drop columns above this missing-value fraction.
- `DECISION_THRESHOLD` (in `src/predict.py`) — fraud probability cut-off; lower
  favours Recall (catching more fraud) as recommended in the report.

---

## Deployment

**Vercel (serverless):** push the repo to GitHub, then import it at vercel.com
(preset "Other"). `vercel.json` + `api/index.py` are already configured; Vercel
installs the lean `requirements.txt`. Or via CLI: `vercel --prod`.

**Containers (Render / Railway / Cloud Run):**
```bash
docker build -t zero-trust-fraud:latest .
docker run -d --restart unless-stopped -p 8000:8000 --name ztfd zero-trust-fraud:latest
```
A `render.yaml` Blueprint and `Procfile` are included. Full notes in
[`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md#8-deployment).
