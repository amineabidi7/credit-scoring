# Credit Scoring v2 — Lending Club default prediction with regulatory RAG

A portfolio-grade credit scoring stack: **XGBoost** for the model, **SHAP**
for per-client explanations, **DiCE** for counterfactuals, **MLflow** for
tracking + Model Registry, and a **RAG layer over Basel III + GDPR PDFs**
that drafts citation-bearing refusal letters via the **Claude API**.
Serving through **FastAPI** and **Streamlit**, packaged in **Docker**.

---

## Why this exists

A model that just outputs a number is unshippable in retail credit. EU
regulators (Basel III, GDPR Article 22) demand explainability *and* a
human-review path. v2 closes the loop:

1. predict default,
2. show *which* features drove the decision,
3. show the *shortest path* to a different decision,
4. draft a regulatory letter that *cites* the actual rule it relies on,
5. expose all of the above behind a versioned API.

---

## Architecture

```
                  ┌──────────────────────────────────────────────┐
                  │          Lending Club raw CSV (1.7 GB)       │
                  └──────────────────┬───────────────────────────┘
                                     │ load_data.py
                                     ▼
                  ┌──────────────────────────────────────────────┐
                  │  feature_engineering_v2.py                   │
                  │  + ratios + interactions + temporal          │
                  │  -> X_train_v2.csv  preprocessor_v2.pkl      │
                  └──────────────────┬───────────────────────────┘
                                     ▼
        training_xgboost_v2.py ─►  xgboost_tuning_v2.py (Optuna)
                                     ▼
                       modele_xgboost_v2_opti.pkl
                                     ▼
                  threshold_tuning_v2.py (profit-optimal)
                                     ▼
                       threshold_v2.pkl + threshold_v2.json
                                     ▼
       ┌─────────────────────────────┴────────────────────────────┐
       │              FastAPI /predict /predict/full              │
       │                        api/main.py                       │
       └─────┬──────────────────┬──────────────────┬──────────────┘
             │                  │                  │
             ▼                  ▼                  ▼
   explain_shap_v2.py   counterfactuals.py   rag/pipeline.py
        (SHAP)              (DiCE)                  │
                                                    ▼
                                    rag/retrieve.py  -> ChromaDB
                                    rag/justify.py   -> Claude (with prompt cache)

                Streamlit (app_v2.py) consumes the same building blocks.
                MLflow tracks every run + registers the best model.
```

---

## Repository layout

```
loan_prediction/
├── data/                              # CSVs, pickles, ChromaDB persist dir
│   └── regulatory_pdfs/               # <-- DROP BASEL III + GDPR PDFs HERE
├── rag/
│   ├── ingest.py                      # PDFs -> ChromaDB
│   ├── retrieve.py                    # SHAP feature -> top-k passages
│   ├── justify.py                     # Claude prompt + cache
│   └── pipeline.py                    # end-to-end client -> letter
├── api/
│   └── main.py                        # FastAPI app
├── feature_engineering_v2.py          # v2 features + preprocessor
├── training_xgboost_v2.py             # baseline v2 model
├── xgboost_tuning_v2.py               # Optuna / RandomizedSearchCV
├── threshold_tuning_v2.py             # F1-opt + profit-opt thresholds
├── explain_shap_v2.py                 # explain_client(...) helper
├── counterfactuals.py                 # DiCE recommendations
├── training_mlflow_v2.py              # full MLflow sweep + registry
├── config_v2.py                       # central knobs (env-overridable)
├── app_v2.py                          # Streamlit dashboard
├── business_simulation.py             # profit-vs-threshold sweep
├── Dockerfile                         # multi-stage
├── docker-compose.yml                 # api + ui + chroma
├── requirements.txt
└── README.md
```

The original v1 files (`feature_engineering.py`, `training_xgboost.py`,
`xgboost_tuning.py`, `threshold_tuning.py`, `explain_shap.py`,
`fairness_analysis.py`, `save_artifacts.py`, `training_mlflow.py`,
`app.py`) are kept untouched as legacy reference.

---

## Setup

```bash
# 1. Python env
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Data — already present in data/ from v1:
#    accepted_2007_to_2018Q4.csv  + lending_club_cleaned.csv
#    (if not, run load_data.py)

# 3. Build v2 features + train + tune + threshold
python feature_engineering_v2.py
python training_xgboost_v2.py            # baseline (fast)
python xgboost_tuning_v2.py --engine auto --trials 40
python threshold_tuning_v2.py

# 4. Track everything in MLflow (Model Registry)
mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 &
python training_mlflow_v2.py

# 5. RAG ingestion (BLOCKER: need PDFs)
#    Drop Basel III + GDPR PDFs in data/regulatory_pdfs/, then:
python -m rag.ingest

# 6. Run serving locally
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn api.main:app --reload --port 8000        # API
streamlit run app_v2.py                          # UI
```

### Docker

```bash
export ANTHROPIC_API_KEY=sk-ant-...
docker compose up --build
# API   : http://localhost:8000/docs
# UI    : http://localhost:8501
# Chroma: http://localhost:8001
```

---

## Configuration

All business + path knobs live in `config_v2.py` and can be overridden via
environment variables prefixed `CRED_`:

| Knob | Default | Env var |
|---|---|---|
| Average loan size | 15 000 | `CRED_AVG_LOAN` |
| Interest rate | 0.10 | `CRED_INTEREST_RATE` |
| Loss-given-default | 1.0 | `CRED_LGD` |
| Min precision for tuning | 0.50 | `CRED_MIN_PRECISION` |

The Claude model is picked via `CLAUDE_MODEL` (default
`claude-sonnet-4-20250514`). `ANTHROPIC_API_KEY` is required for the RAG
justification step only.

---

## v1 → v2 delta (what's new)

| Area | v1 | v2 |
|---|---|---|
| Features | one-hot of raw fields | + financial ratios, interactions, temporal |
| Preprocessing | inline `pd.get_dummies` | persisted `ColumnTransformer` |
| Tuning | RandomizedSearchCV / 10 trials / ROC-AUC | Optuna / 40 trials / recall-at-precision |
| Threshold | hardcoded `0.27` | profit-optimal from cost matrix, config-driven |
| Explainability | global summary (logistic) | per-client TreeExplainer + waterfall |
| Counterfactuals | – | DiCE genetic, actionable features only |
| MLflow | 1 run, params + AUC | sweep + SHAP + PR + threshold + Model Registry |
| Regulatory | – | Basel III + GDPR RAG → cited refusal letter |
| Serving | Streamlit only | FastAPI + Streamlit + Docker Compose |
| Fairness | RENT vs OWN audit | unchanged (`fairness_analysis.py` still works) |

---

## Pitches (one-liners per step)

1. **Features** — domain-driven credit ratios, raw fields → risk signals lenders actually use.
2. **Training** — gradient boosting tuned to catch 8/10 defaulters without drowning in false alarms.
3. **Threshold** — cutoff picked by euros, not accuracy; maximizes portfolio profit.
4. **SHAP** — every decision traceable to the factors that drove it.
5. **Counterfactuals** — don't just refuse; tell the client the shortest path to a yes.
6. **MLflow** — every model versioned and comparable, full audit trail.
7. **RAG ingest** — indexed banking regulation into a searchable vector store: the compliance brain.
8. **Retrieve** — links the model's reasons to the exact regulation that governs them.
9. **Justify** — GDPR/Basel-cited refusal letters, legally defensible and human-readable.
10. **Pipeline** — one call: prediction → fully cited regulatory explanation.
11. **FastAPI** — production REST API, integrates into any lending workflow.
12. **Streamlit** — interactive dashboard, analysts simulate scenarios and read the *why*.
13. **Docker** — whole stack ships in one `docker compose up`, reproducible anywhere.
14. **Docs** — portfolio-ready; a recruiter sees the whole story in 60 seconds.

---

## Known gaps / next steps

- **PDF blocker**: `rag/ingest.py` requires you to drop Basel III + GDPR
  PDFs in `data/regulatory_pdfs/`. Until that's done, `/predict/full` and
  the RAG panel in the UI fall back to a templated letter (no citations).
- Training was authored locally — the 5 GB+ `X_train_v2.csv` will sit on
  the host; run training on a machine with ≥16 GB RAM.
- The Streamlit `What-If` does not yet refresh SHAP — only the
  probability. Adding live SHAP would require re-running TreeExplainer per
  slider move; left as a future tweak for latency reasons.
