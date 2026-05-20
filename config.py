"""
Central configuration: business cost matrix + artifact paths.

Override any business value from the environment with the CRED_<KEY> prefix.
Example: CRED_AVG_LOAN=20000 python threshold_tuning.py
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict


def _env_float(name: str, default: float) -> float:
    v = os.getenv(f"CRED_{name}")
    return float(v) if v is not None else default


@dataclass(frozen=True)
class BusinessConfig:
    avg_loan: float = _env_float("AVG_LOAN", 15_000.0)
    interest_rate: float = _env_float("INTEREST_RATE", 0.10)
    loss_given_default: float = _env_float("LGD", 1.0)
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
    model: str = "data/model_xgboost.pkl"
    model_baseline: str = "data/model_xgboost_baseline.pkl"
    features: str = "data/features.pkl"
    preprocessor: str = "data/preprocessor.pkl"
    raw_schema: str = "data/raw_schema.pkl"
    threshold: str = "data/threshold.pkl"
    threshold_json: str = "data/threshold.json"
    chroma_dir: str = "data/chroma"
    regulatory_pdfs_dir: str = "data/regulatory_pdfs"


BUSINESS = BusinessConfig()
PATHS = Paths()


def as_dict() -> dict:
    return {"business": asdict(BUSINESS), "paths": asdict(PATHS)}
