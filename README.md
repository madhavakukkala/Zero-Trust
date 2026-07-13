# Zero-Trust Fraud Detection — The Security Trinity

A production-style **credit-card fraud detection** system built on the
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset.
It benchmarks six machine-learning models, serves the best serverless-friendly one
behind a **FastAPI** backend, explains every decision with lightweight
**Explainable-AI**, and presents it all through a clean, editorial web dashboard
framed around a Zero-Trust "Security Trinity" (Confidentiality · Continuous
Authentication · Device Trust).

> This is the runnable engineering implementation of the concepts in
> `mini Project Report.docx`.

---

## Table of contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started (run locally)](#getting-started-run-locally)
- [Retraining the model](#retraining-the-model)
- [Using the dashboard](#using-the-dashboard)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)

---

## Highlights

| Layer | What it does |
|-------|--------------|
| **Data** | Merges `train_transaction` + `train_identity` on `TransactionID`, reduces memory, drops >90%-missing columns, stratified sampling |
| **Preprocessing** | Median / most-frequent imputation, scaling, one-hot encoding — a single scikit-learn `ColumnTransformer` |
| **Models** | Logistic Regression, AdaBoost, Random Forest, **HistGradientBoost** (served), XGBoost, LightGBM — ranked by ROC-AUC / Recall |
| **Explainability** | scikit-learn-only XAI: **permutation importance** (global) + **occlusion** (per-transaction), no heavy dependencies |
| **Decision policy** | Turns a fraud probability into a Zero-Trust action: Allow / Challenge / Block |
| **Web app** | FastAPI backend + single-page dashboard: live scoring, trust gauge, benchmark table, importance chart |
| **Deploy** | Serverless-ready (Vercel) and container-ready (Docker / Render / Railway / Cloud Run) |

**Why is the served model not XGBoost?** XGBoost wins the benchmark, but the
*deployed* model is a scikit-learn `HistGradientBoostingClassifier` — within
~0.007 AUC of XGBoost, with the **best recall of all models**, and no heavy native
dependency. That keeps the runtime small enough for serverless hosting while
staying just as accurate.

---

## How it works

```
   IEEE-CIS CSVs            ┌──────────────┐   merge · sample · reduce memory
   (archive/)  ───────────► │ data_loader  │   drop >90%-missing columns
                            └──────┬───────┘
                                   ▼
                            ┌──────────────┐   median/mode impute · scale
                            │ preprocess   │   one-hot encode (ColumnTransformer)
                            └──────┬───────┘
                                   ▼
      ┌──────────────────── train.py ───────────────────┐
      │ LogReg · AdaBoost · RandomForest · HistGB ·      │  benchmark by ROC-AUC
      │ XGBoost · LightGBM  →  pick best sklearn-native  │  + permutation importance
      └───────────────┬──────────────────┬──────────────┘
                      ▼                  ▼
       models/best_model.joblib   reports/benchmark_results.json
       models/feature_meta.json   reports/shap_global.json
                      │                  │
                      ▼                  ▼
      ┌──────────── app/main.py (FastAPI) ──────────────┐
      │  /api/predict · /api/benchmark · /api/schema ·   │
      │  /api/shap-global   +   static dashboard          │
      └───────────────────────┬─────────────────────────┘
                              ▼
                    Browser dashboard (localhost:8000)
```

**Handling class imbalance.** Fraud is ~3.5% of transactions, so accuracy is
misleading (a "never fraud" model scores ~96.5%). The pipeline optimises for
**ROC-AUC and Recall** and uses `class_weight="balanced"` / `scale_pos_weight` to
minimise Type-II errors (missed fraud).

**Explainability, without the bloat.**
- *Global:* permutation importance over the **raw** columns → interpretable
  signals (`card6`, `C13`, `TransactionAmt`, …), not one-hot codes.
- *Local:* occlusion — reset one feature to its dataset-typical default and
  measure how the fraud probability moves. A positive shift means that feature
  *raised* risk versus a normal transaction. Needs only `predict_proba`.

**Zero-Trust decision policy.**

| Fraud probability | Risk band | Recommended action |
|---|---|---|
| ≥ 0.60 | 🔴 HIGH | Block & step-up authentication |
| ≥ 0.30 | 🟠 MEDIUM | Challenge (OTP / biometric re-verify) |
| < 0.30 | 🟢 LOW | Allow |

`trust_score = (1 − probability) × 100`. The 0.30 threshold favours Recall.

---

## Tech stack

- **Python 3.10**, pandas, NumPy, scikit-learn
- **XGBoost / LightGBM** (benchmark only — not required at runtime)
- **FastAPI + Uvicorn** for the API
- **Vanilla HTML/CSS/JS** dashboard (Inter + Newsreader-italic, green/white theme)
- **Docker** / **Vercel** for deployment

---

## Project structure

```
Sivasaiproject/
├── archive/                 # IEEE-CIS dataset CSVs (not committed — 1.3 GB)
├── src/
│   ├── config.py            # paths + parameters (sample size, threshold…)
│   ├── data_loader.py       # merge / sample / memory-reduce / drop-missing
│   ├── preprocess.py        # ColumnTransformer pipeline
│   ├── train.py             # train + benchmark all models, save artifacts
│   ├── explain.py           # permutation importance + occlusion explanations
│   └── predict.py           # inference service used by the API
├── app/
│   ├── main.py              # FastAPI backend
│   └── static/              # index.html, style.css, app.js (dashboard)
├── api/index.py             # Vercel serverless entrypoint (ASGI)
├── models/                  # best_model.joblib, feature_meta.json (committed)
├── reports/                 # benchmark_results.json, shap_global.json (committed)
├── docs/DOCUMENTATION.md    # full technical documentation
├── run.py                   # CLI: train | explain | serve | all
├── vercel.json              # Vercel serverless config
├── Dockerfile               # container image
├── render.yaml / Procfile   # container-host deploy configs
├── requirements.txt         # lean runtime deps (Vercel + Docker install this)
└── requirements-dev.txt     # runtime + training libs (xgboost, lightgbm)
```

---

## Getting started (run locally)

The trained model is committed, so you can run the app **without the dataset and
without training**.

### 1. Prerequisites
- Python **3.10+**
- `git` (to clone)

### 2. Clone
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 3. Create a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install runtime dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
python run.py serve
```
Open **http://127.0.0.1:8000** in your browser. 🎉

That's it — the dashboard loads the committed model, benchmark, and importance
report. Try scoring a transaction (e.g. a large amount on a credit card from a
mobile device) and watch the risk band and explanation update.

> Prefer Uvicorn directly? `uvicorn app.main:app --reload` does the same.

---

## Retraining the model

Only needed if you want to re-run the benchmark from scratch (e.g. on more data).
This requires the **dataset** and the **training extras**.

### 1. Add the dataset
Download the IEEE-CIS Fraud Detection CSVs and place them in `archive/`:
```
archive/train_transaction.csv
archive/train_identity.csv
archive/test_transaction.csv      (optional)
archive/test_identity.csv         (optional)
archive/sample_submission.csv     (optional)
```

### 2. Install training dependencies
```bash
pip install -r requirements-dev.txt      # adds xgboost + lightgbm
```

### 3. Train and explain
```bash
python run.py train      # benchmark 6 models, save the served model + results
python run.py explain    # compute global permutation-importance report
```
Or do everything (train → explain → serve) at once:
```bash
python run.py all
```

A full run takes ~3–4 minutes on the default 60,000-row stratified sample. To use
the **entire** dataset, set `SAMPLE_ROWS = None` in `src/config.py`.

### Benchmark (default 60k-row sample)

| Model | ROC-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| **XGBoost** (benchmark winner) | **0.911** | 0.683 | 0.332 | 0.447 | 0.941 |
| LightGBM | 0.907 | 0.683 | 0.328 | 0.443 | 0.940 |
| **HistGradientBoost** (served) | 0.905 | **0.752** | 0.221 | 0.342 | 0.899 |
| Random Forest | 0.896 | 0.264 | 0.910 | 0.410 | 0.973 |
| Logistic Regression | 0.845 | 0.705 | 0.154 | 0.253 | 0.855 |
| AdaBoost | 0.628 | 0.276 | 0.324 | 0.298 | 0.955 |

*Numbers shift with `SAMPLE_ROWS`, the random seed, and the decision threshold.*

---

## Using the dashboard

The single page has four sections:

1. **The Security Trinity** — the three Zero-Trust pillars.
2. **Risk engine** — fill in a few human-readable fields (amount, card type,
   device, email domain…) and click **Evaluate transaction**. You get:
   - a **trust gauge** (0–100) and a **risk band** (Low / Medium / High),
   - the **recommended action**, and
   - a **"Why this decision"** breakdown — plain-language reasons with ↑ raises /
     ↓ lowers tags. Fields you don't fill are auto-completed from dataset defaults.
3. **Model benchmark** — the live results table (best model flagged).
4. **What drives the model** — global feature importance.

---

## API reference

Base URL (local): `http://127.0.0.1:8000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Dashboard (HTML) |
| `GET`  | `/api/health` | Service + model status |
| `GET`  | `/api/schema` | Form fields, dropdown choices, defaults |
| `GET`  | `/api/benchmark` | Model benchmark table |
| `GET`  | `/api/shap-global` | Global feature importance |
| `POST` | `/api/predict` | Score a transaction |

### `POST /api/predict`

Request:
```json
{
  "fields": {
    "TransactionAmt": 1500,
    "ProductCD": "C",
    "card6": "credit",
    "DeviceType": "mobile"
  }
}
```

Response:
```json
{
  "fraud_probability": 0.6911,
  "is_fraud": true,
  "trust_score": 30.9,
  "risk_band": "HIGH",
  "recommended_action": "Block & step-up authentication",
  "threshold": 0.3,
  "model": "HistGradientBoost",
  "explanation": [
    { "reason": "Transaction amount = 1,500", "direction": "increases risk",
      "impact": 0.2896, "up": true },
    { "reason": "Card type is \"credit\"", "direction": "increases risk",
      "impact": 0.0589, "up": true }
  ]
}
```

Example with `curl`:
```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"fields":{"TransactionAmt":1500,"card6":"credit","DeviceType":"mobile"}}'
```

Interactive API docs are available at **http://127.0.0.1:8000/docs** (FastAPI /
Swagger UI).

---

## Configuration

Edit `src/config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `SAMPLE_ROWS` | `60_000` | Rows sampled for training (`None` = full ~590k dataset) |
| `MISSING_THRESHOLD` | `0.90` | Drop columns above this missing-value fraction |
| `TEST_SIZE` | `0.20` | Hold-out test split |
| `RANDOM_STATE` | `42` | Reproducibility seed |

Decision threshold lives in `src/predict.py` (`DECISION_THRESHOLD = 0.30`) —
lower it to catch more fraud (higher recall), raise it to reduce false alarms.

---

## Deployment

The runtime is scikit-learn-only, so it deploys both serverless and containerized.
Serving needs only the committed `models/` + `reports/` — **not** the dataset.

### Vercel (serverless)
1. Push this repo to GitHub.
2. On [vercel.com](https://vercel.com): **Add New → Project → Import** the repo,
   framework preset **Other**, then **Deploy**.
   (`vercel.json` and `api/index.py` are already configured; Vercel installs the
   lean `requirements.txt`.)
- CLI alternative: `npm i -g vercel && vercel --prod`.

### Docker (Render / Railway / Cloud Run / self-host)
```bash
docker build -t zero-trust-fraud:latest .
docker run -d --restart unless-stopped -p 8000:8000 --name ztfd zero-trust-fraud:latest
# → http://localhost:8000
```
A `render.yaml` Blueprint and `Procfile` are included. The image honours a
platform-provided `$PORT`. See `docs/DOCUMENTATION.md` §8 for full notes.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Address already in use` on port 8000 | Another server is running — stop it, or use `uvicorn app.main:app --port 8001`. |
| `/api/benchmark` returns 503 "Run train first" | Artifacts missing — run `python run.py train` (needs `requirements-dev.txt` + dataset). |
| `ModuleNotFoundError: xgboost` when serving | You don't need it to serve. Only `requirements-dev.txt` (training) installs xgboost. |
| Fonts look plain | The dashboard loads Inter + Newsreader from Google Fonts; needs internet on first load. |
| Retraining is slow / low on memory | Lower `SAMPLE_ROWS` in `src/config.py`. |

---

## FAQ

**Do I need the dataset to run the app?** No. The trained model is committed —
`pip install -r requirements.txt` then `python run.py serve`. You only need the
dataset to *retrain*.

**Is this a real fraud model?** It's a faithful, benchmarked implementation on a
public dataset for educational/demo use — not a production banking control.

**Where's the full write-up?** `docs/DOCUMENTATION.md` maps every section of the
project report to code and explains each design decision.

---

*Built with FastAPI · scikit-learn · XGBoost · IEEE-CIS Fraud Detection dataset.*
