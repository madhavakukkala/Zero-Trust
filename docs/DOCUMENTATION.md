# Zero-Trust Fraud Detection — Technical Documentation

**Project:** Zero-Trust & The "Security Trinity" — a multimodal framework for
mobile-banking security and AI-driven fraud model benchmarking.
**Dataset:** IEEE-CIS Fraud Detection (Vesta Corporation).
**Stack:** Python 3.10 · pandas · scikit-learn · XGBoost / LightGBM · SHAP ·
FastAPI.

This document is the engineering companion to the report
(`mini Project Report.docx`). It explains **what was built, why, how to run it,
how each part maps to the report, and how to deploy it.**

---

## 1. Overview & scope

The report describes a broad strategic vision (Zero-Trust architecture, the
Security Trinity, behavioural biometrics, BiLSTM distress prediction, XAI, and a
52-week roadmap). Of these, the parts that are **backed by the available data
and are directly buildable** are:

1. **Fraud-detection model benchmarking** (report §5)
2. **Explainable AI — SHAP** (report §6)
3. A **Zero-Trust decision layer** that turns a probability into an allow /
   challenge / block action (report §2, §4)

This codebase implements those three, wired together behind a website. The
conceptual pillars (biometrics, device trust, fuzzy fusion) are represented on
the dashboard as the framing narrative and as the **decision policy** applied to
the model output. Deep-learning distress prediction (BiLSTM) and biometric
fusion are documented as **future scope** (see §9) because the dataset does not
contain the sequential corporate-financial or biometric signals they require.

### Report → code map

| Report section | Concept | Where it lives |
|---|---|---|
| §2 Zero-Trust, "never trust always verify" | Decision policy on every txn | `src/predict.py` (`risk_band`, `recommended_action`) |
| §4 Security Trinity | Framing + policy | `app/static/index.html`, `src/predict.py` |
| §5 Model benchmarking | Train & rank models | `src/train.py`, `reports/benchmark_results.json` |
| §5 Recall priority (Type-II errors) | Low decision threshold, class weighting | `src/train.py`, `src/predict.py` |
| §6 Interpretability gap / SHAP | XAI layer | `src/explain.py` |
| §6 LIME "plain-text reason" | Per-transaction reasons on the UI | `explain_instance` + dashboard |
| §7 Roadmap | Deployment path | this doc §8 |
| §8 Future scope (BiLSTM, federated) | Documented next steps | this doc §9 |

---

## 2. Architecture

```
                       ┌─────────────────────────────┐
   IEEE-CIS CSVs  ───► │  src/data_loader.py          │  merge + sample +
   (archive/)          │  reduce_mem, drop >90% NaN    │  memory reduction
                       └──────────────┬──────────────┘
                                      ▼
                       ┌─────────────────────────────┐
                       │  src/preprocess.py           │  impute · scale · one-hot
                       │  ColumnTransformer            │
                       └──────────────┬──────────────┘
                                      ▼
        ┌──────────────── src/train.py ─────────────────┐
        │  LogReg · AdaBoost · RandomForest · XGBoost ·  │
        │  LightGBM  →  evaluate → pick best (ROC-AUC)   │
        └──────────────┬─────────────────┬──────────────┘
                       ▼                 ▼
        models/best_model.joblib   reports/benchmark_results.json
        models/feature_meta.json   reports/shap_global.json
                       │                 │
                       ▼                 ▼
        ┌──────────── app/main.py (FastAPI) ────────────┐
        │  /api/predict  /api/benchmark  /api/schema     │
        │  /api/shap-global   +   static dashboard        │
        └──────────────┬────────────────────────────────┘
                       ▼
              Browser dashboard (Security Trinity + live scoring + XAI)
```

---

## 3. The data pipeline (`src/data_loader.py`)

- **Merge** — `train_transaction.csv` (target `isFraud`) is left-joined with
  `train_identity.csv` on `TransactionID`.
- **Sampling** — the full training set is ~590k rows × 430+ columns. For
  laptop-friendly iteration we take a **stratified sample** (`SAMPLE_ROWS`,
  default 60,000) that preserves the ~3.5% fraud rate. Set `SAMPLE_ROWS = None`
  in `src/config.py` to train on everything.
- **Memory reduction** — numeric columns are down-cast (`int32` / `float32`),
  roughly halving RAM use.
- **Missing-value pruning** — columns with **> 90% missing** are dropped
  (`MISSING_THRESHOLD`), matching the report's data-cleaning step. In the default
  run this removes 12 columns, leaving **420 features**.

## 4. Preprocessing (`src/preprocess.py`)

A single `ColumnTransformer`:

| Column type | Steps |
|---|---|
| Numeric | median imputation → `StandardScaler` |
| Categorical | most-frequent imputation → `OneHotEncoder(handle_unknown="ignore", min_frequency=20)` |

`min_frequency=20` collapses rare categories to keep dimensionality manageable.
The transformer emits a **NumPy** matrix (not a named DataFrame) on purpose:
LightGBM rejects one-hot feature names containing special characters such as
`P_emaildomain_gmail.com`.

## 5. Models & benchmarking (`src/train.py`)

Six classifiers spanning the report's model classes:

| Report class | Model | Notes |
|---|---|---|
| Shallow / interpretable | Logistic Regression | `class_weight="balanced"` |
| Ensemble | AdaBoost (depth-1 trees) | |
| Ensemble | Random Forest | 200 trees, balanced |
| Boosting | **HistGradientBoost** | scikit-learn-native — **the served model** |
| Boosting | **XGBoost** | `scale_pos_weight` = neg/pos, hist tree method |
| Boosting | LightGBM | balanced, 300 estimators |

**Served vs. benchmark winner.** XGBoost tops the benchmark, but the *deployed*
model is `HistGradientBoostingClassifier` — it scores within ~0.007 AUC of XGBoost
(and the **best recall of all**), yet is scikit-learn-native, so the runtime needs
no xgboost/lightgbm shared libraries and fits serverless size limits. `train.py`
picks the best `SERVING_SAFE` model as the served artifact.

**Class imbalance** (fraud ≈ 3.5%) is handled two ways, as the report stresses
minimising Type-II errors: `class_weight="balanced"` for the sklearn models and
`scale_pos_weight = negatives / positives` for the boosters.

Each model is wrapped in a `Pipeline(preprocessor → classifier)` so preprocessing
is fit only on the training fold (no leakage), evaluated on a stratified 20% test
split, and ranked by **ROC-AUC**.

### 5.1 Benchmark results (default 60k-row sample)

| Model | ROC-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| **XGBoost** ⭐ (benchmark winner) | **0.911** | 0.683 | 0.332 | 0.447 | 0.941 |
| LightGBM | 0.907 | 0.683 | 0.328 | 0.443 | 0.940 |
| **HistGradientBoost** 🚀 (served) | 0.905 | **0.752** | 0.221 | 0.342 | 0.899 |
| Random Forest | 0.896 | 0.264 | 0.910 | 0.410 | 0.973 |
| Logistic Regression | 0.845 | 0.705 | 0.154 | 0.253 | 0.855 |
| AdaBoost | 0.628 | 0.276 | 0.324 | 0.298 | 0.955 |

**Reading the table** — accuracy alone is misleading on imbalanced fraud data
(a "predict never-fraud" model scores ~96.5%). ROC-AUC and Recall matter more.
XGBoost gives the best ranking (AUC 0.911) while catching ~68% of fraud. Random
Forest has very high precision but poor recall (misses most fraud) — the classic
Type-II error the report warns against. This mirrors the report's conclusion that
**gradient boosting dominates on tabular financial data.**

> Numbers will shift with `SAMPLE_ROWS`, the random seed, and the decision
> threshold. Training on the full dataset raises AUC further.

### 5.2 Artifacts written

| File | Purpose |
|---|---|
| `models/best_model.joblib` | Full pipeline (preprocess + best model) for inference |
| `models/feature_meta.json` | Column schema, per-column defaults, UI field choices |
| `reports/benchmark_results.json` | Metric table consumed by the dashboard |

## 6. Explainable AI (`src/explain.py`)

The report's §6 "Interpretability Gap" is addressed with **dependency-light XAI
that needs only the model's `predict_proba`** — no SHAP/xgboost at runtime, so
the service stays small enough for serverless hosting.

- **Global** (`build_global_report`) — **permutation importance** over the *raw*
  columns. Because it permutes the pipeline's raw inputs, the ranking is in terms
  of original signals (`TransactionAmt`, `card6`, `C13`, …) rather than one-hot
  codes — more interpretable than transformed-feature SHAP. Saved to
  `reports/shap_global.json`; charted on the dashboard.
- **Local** (`explain_instance`) — **occlusion**: for each candidate feature,
  reset it to its dataset-typical default and measure how the fraud probability
  moves. A positive shift means the feature pushed risk *up* relative to a typical
  transaction. This is a faithful, model-agnostic local explanation (a simplified
  LIME) that produces the plain-language "why" the report describes
  (e.g. *"Transaction amount = 1,500 → increases risk"*). Candidate features are
  the human-facing key fields plus the top permutation-importance drivers
  (`feature_meta.json → explain_candidates`).

**Why not SHAP?** SHAP pulls in `numba`/`llvmlite` (100 MB+) and the tree
explainers are tied to specific xgboost versions. Occlusion + permutation
importance give equivalent, more portable explanations with zero extra
dependencies — the whole serving stack is scikit-learn only.

## 7. Web application (`app/`)

FastAPI backend serving a single-page dashboard.

### 7.1 API

| Method | Route | Description |
|---|---|---|
| GET | `/` | Dashboard (HTML) |
| GET | `/api/health` | Service + model status |
| GET | `/api/benchmark` | Benchmark table |
| GET | `/api/schema` | Form fields, dropdown choices, defaults |
| GET | `/api/shap-global` | Global SHAP importance |
| POST | `/api/predict` | Score a transaction |

`POST /api/predict` request body:

```json
{ "fields": { "TransactionAmt": 1200, "ProductCD": "C",
              "card6": "credit", "DeviceType": "mobile" } }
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
      "impact": 0.2896, "up": true }, ...
  ]
}
```

Only a handful of human-readable fields are required; every other model feature
is auto-filled from training-set defaults in `feature_meta.json`, so the model
always receives a complete, correctly-typed row.

### 7.2 Zero-Trust decision policy

The raw probability is converted into a Security-Trinity action:

| Probability | Band | Action |
|---|---|---|
| ≥ 0.60 | HIGH | Block & step-up authentication |
| ≥ 0.30 | MEDIUM | Challenge (OTP / biometric re-verification) |
| < 0.30 | LOW | Allow |

`trust_score = (1 − probability) × 100`. The 0.30 threshold favours Recall, per
the report's Type-II-error priority. Tune it in `src/predict.py`.

### 7.3 Dashboard sections

1. **The Security Trinity** — Confidentiality · Continuous Authentication ·
   Device Trust (report §4).
2. **Live Transaction Risk Engine** — form → trust gauge, risk band, occlusion
   reasons.
3. **Model Benchmark** — live table from the training run.
4. **Global Feature Importance** — permutation-importance bar chart (raw signals).

---

## 8. Deployment

The app is a standard ASGI service. Serving needs only the prebuilt artifacts
(`models/` + `reports/`) — the large `archive/` CSVs are **not** required at
runtime. Because the served model is scikit-learn-native, the runtime footprint
(`requirements.txt`) is small enough for **serverless** hosting.

### 8.1 Vercel (serverless — primary target)

Files: `api/index.py` (ASGI entrypoint re-exporting the FastAPI `app`),
`vercel.json` (routes all traffic to the function), `.vercelignore` (keeps the
dataset out of the upload). Vercel installs the root `requirements.txt` (lean:
no xgboost/lightgbm/shap → ~170 MB unzipped, under the 250 MB function limit).

```bash
# Option A — dashboard: push to GitHub, then vercel.com → Add New → Project →
#            import the repo. Framework preset "Other". Deploy.
# Option B — CLI:
npm i -g vercel
vercel            # preview deploy
vercel --prod     # production deploy
```

The committed `models/best_model.joblib` (~1 MB) + `reports/*.json` ship with the
function, so no training happens in the cloud. `python-multipart`/`uvicorn` are
unused on Vercel but harmless.

> Note: the `Dockerfile` path (below) is an alternative for container hosts and is
> **not** used by Vercel — Vercel builds the function from `requirements.txt`.

### 8.2 Container hosts (Render / Railway / Cloud Run)

Deployment files included in the repo:

| File | Purpose |
|---|---|
| `Dockerfile` | Production image (serving only, copies prebuilt artifacts) |
| `.dockerignore` | Excludes the dataset and dev cruft from the image |
| `requirements-serve.txt` | Lean runtime deps (no training/plotting libs) |
| `Procfile` | Heroku / Render native process definition |
| `render.yaml` | One-click Render Blueprint |

**Local / single box**
```bash
python run.py serve                                            # dev
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2    # production
```

**Docker (recommended — this is how the project is deployed)**
```bash
docker build -t zero-trust-fraud:latest .
docker run -d --restart unless-stopped -p 8000:8000 --name ztfd zero-trust-fraud:latest
# → http://localhost:8000   (health check: /api/health)
```
The image is ~590 MB and starts in a couple of seconds. The `CMD` honours a
platform-provided `$PORT`, so the same image runs unmodified on Render, Railway,
Google Cloud Run, Azure Container Apps, or AWS ECS/Fargate.

**Cloud (Render Blueprint)** — push the repo to GitHub, then in Render choose
**New + → Blueprint** and point it at this repo; `render.yaml` provisions a free
Docker web service with a `/api/health` health check. Railway / Cloud Run: point
them at the `Dockerfile`. Ship the prebuilt `models/` + `reports/` (already
committed) or run `python run.py train && python run.py explain` as a build step.

**Production notes**
- Restrict `CORSMiddleware` `allow_origins` to your front-end domain.
- Terminate HTTPS at the platform's load balancer (Confidentiality pillar).
- Scale with `--workers N` (stateless — the model is loaded per worker and cached).

---

## 9. Future scope (from report §8, not yet implemented)

These require data or infrastructure beyond the current dataset and are the
natural next milestones:

- **BiLSTM-FRP distress prediction** — sequential deep model for corporate
  financial distress; needs time-series financial-ratio data + SMOTE-Tomek
  balancing.
- **Behavioural biometric fusion** — Mamdani fuzzy fusion of keystroke/swipe/
  voice signals for continuous authentication; needs a mobile telemetry feed.
- **Federated learning** — train across banks without pooling raw data.
- **Quantum-resistant tokenization** — post-quantum crypto for the session layer.
- **Full-dataset training + hyper-parameter search** and a stacked
  meta-ensemble (RF + XGB + NN) to chase the report's 96–98% target.

---

## 10. Reproducing everything

```bash
pip install -r requirements.txt
python run.py train      # ~1–2 min on the 60k sample
python run.py explain    # global SHAP report
python run.py serve      # http://127.0.0.1:8000
```

Tuning knobs: `src/config.py` (`SAMPLE_ROWS`, `MISSING_THRESHOLD`,
`RANDOM_STATE`) and `DECISION_THRESHOLD` in `src/predict.py`.
