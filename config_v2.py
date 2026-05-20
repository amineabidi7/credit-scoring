"""
config_v2.py
------------
Central knobs for the v2 pipeline. Threshold tuning, FastAPI, Streamlit and
the business simulator all import from here so nothing is hardcoded twice.

Override any value from the environment with the CRED_<KEY> prefix.
e.g. CRED_AVG_LOAN=20000 python threshold_tuning_v2.py
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict


def _env_float(name: str, default: float) -> float:
    v = os.getenv(f"CRED_{name}")
    return float(v) if v is not None else default


def _env_int(name: str, default: int) -> int:
    v = os.getenv(f"CRED_{name}")
    return int(v) if v is not None else default


@dataclass(frozen=True)
class BusinessConfig:
    avg_loan: float = _env_float("AVG_LOAN", 15_000.0)
    interest_rate: float = _env_float("INTEREST_RATE", 0.10)
    loss_given_default: float = _env_float("LGD", 1.0)  # fraction of principal lost
    min_precision: float = _env_float("MIN_PRECISION", 0.50)

    @property
    def gain_per_good_loan(self) -> float:
        return self.avg_loan * self.interest_rate

    @property
    def loss_per_default(self) -> float:
        return -self.avg_loan * self.loss_given_default

    @property
    def opportunity_cost_per_rejection(self) -> float:
        return -self.gain_per_good_loan


@dataclass(frozen=True)
class Paths:
    data_dir: str = "data"
    model_v2: str = "data/modele_xgboost_v2_opti.pkl"
    model_v2_baseline: str = "data/modele_xgboost_v2.pkl"
    features_v2: str = "data/features_v2.pkl"
    preprocessor_v2: str = "data/preprocessor_v2.pkl"
    raw_schema_v2: str = "data/raw_schema_v2.pkl"
    threshold_v2: str = "data/threshold_v2.pkl"
    threshold_v2_json: str = "data/threshold_v2.json"
    chroma_dir: str = "data/chroma_v2"
    regulatory_pdfs_dir: str = "data/regulatory_pdfs"


BUSINESS = BusinessConfig()
PATHS = Paths()


def as_dict() -> dict:
    return {"business": asdict(BUSINESS), "paths": asdict(PATHS)}
