"""
api/main.py
-----------
FastAPI serving layer for Credit Scoring v2.

    uvicorn api.main:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health
    POST /predict           -> score + decision + SHAP
    POST /predict/full      -> score + decision + SHAP + counterfactuals + RAG letter

Artifacts (model, preprocessor, features, threshold) are loaded once at
startup via lifespan().
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_v2 import PATHS

ARTIFACTS: dict = {}


class ClientPayload(BaseModel):
    """Raw client fields as a lender would type them — pre-encoding."""
    loan_amnt: float = Field(..., gt=0, le=1_000_000)
    term: int = Field(..., description="36 or 60")
    int_rate: float = Field(..., ge=0, le=50)
    installment: float = Field(..., ge=0)
    grade: str
    sub_grade: str
    emp_length: float = Field(..., ge=0, le=10)
    home_ownership: str
    annual_inc: float = Field(..., gt=0)
    verification_status: str
    purpose: str
    dti: float = Field(..., ge=0)
    earliest_cr_line: str = Field(..., description="e.g. 'Jan-2010'")
    issue_d: Optional[str] = Field(None, description="e.g. 'Mar-2018'")
    open_acc: float = 0
    pub_rec: float = 0
    revol_bal: float = 0
    revol_util: float = 0
    total_acc: float = 0
    mort_acc: float = 0
    pub_rec_bankruptcies: float = 0
    application_type: str = "Individual"


class PredictResponse(BaseModel):
    probability: float
    threshold: float
    decision: str
    shap_top: list[dict]
    warnings: list[str] = []


class FullResponse(PredictResponse):
    counterfactuals: list[dict] = []
    rag: Optional[dict] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[api] loading artifacts ...")
    pre_path = Path(PATHS.preprocessor_v2)
    model_path = Path(PATHS.model_v2)
    if not model_path.exists():
        model_path = Path(PATHS.model_v2_baseline)
    if not pre_path.exists() or not model_path.exists():
        raise RuntimeError(
            f"Missing artifacts. Run feature_engineering_v2.py + training_xgboost_v2.py first.\n"
            f"Looked for: {pre_path}, {model_path}"
        )

    ARTIFACTS["preprocessor"] = joblib.load(pre_path)
    ARTIFACTS["model"] = joblib.load(model_path)
    ARTIFACTS["features"] = joblib.load(PATHS.features_v2)
    ARTIFACTS["threshold"] = float(joblib.load(PATHS.threshold_v2)) if Path(PATHS.threshold_v2).exists() else 0.5
    print(f"[api] loaded model={model_path.name} threshold={ARTIFACTS['threshold']:.4f} n_features={len(ARTIFACTS['features'])}")
    yield
    ARTIFACTS.clear()


app = FastAPI(
    title="Credit Scoring v2 API",
    version="2.0.0",
    description="XGBoost + SHAP + DiCE + RAG (Basel III / GDPR) credit decision engine.",
    lifespan=lifespan,
)


def _preprocess(payload: ClientPayload) -> pd.DataFrame:
    """Apply the same feature engineering + ColumnTransformer used in training."""
    from feature_engineering_v2 import add_v2_features

    raw = pd.DataFrame([payload.model_dump()])
    if raw["issue_d"].isna().all():
        raw["issue_d"] = "Dec-2018"
    raw = add_v2_features(raw)
    encoded = ARTIFACTS["preprocessor"].transform(raw)
    df = pd.DataFrame(encoded, columns=ARTIFACTS["features"]).astype(np.float32)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    return df


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": "model" in ARTIFACTS,
        "n_features": len(ARTIFACTS.get("features", [])),
        "threshold": ARTIFACTS.get("threshold"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: ClientPayload):
    try:
        x = _preprocess(payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"preprocessing failed: {e}")

    from rag.pipeline import full_decision
    result = full_decision(x, threshold=ARTIFACTS["threshold"],
                           include_counterfactuals=False, include_rag=False)
    return result


@app.post("/predict/full", response_model=FullResponse)
def predict_full(payload: ClientPayload):
    try:
        x = _preprocess(payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"preprocessing failed: {e}")

    from rag.pipeline import full_decision
    return full_decision(x, threshold=ARTIFACTS["threshold"],
                         include_counterfactuals=True, include_rag=True)
