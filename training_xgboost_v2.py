"""
training_xgboost_v2.py
----------------------
Baseline XGBoost v2 — trained on the v2 feature set.
Use this for a quick first-pass result; xgboost_tuning_v2.py searches for
better hyperparameters.

Reads:  data/{X_train_v2.csv, X_test_v2.csv, y_train_v2.csv, y_test_v2.csv}
Writes: data/modele_xgboost_v2.pkl
        data/metrics_xgboost_v2_baseline.json
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from xgboost import XGBClassifier

DATA = Path("data")


def load() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    X_train = pd.read_csv(DATA / "X_train_v2.csv", dtype=np.float32)
    X_test = pd.read_csv(DATA / "X_test_v2.csv", dtype=np.float32)
    y_train = pd.read_csv(DATA / "y_train_v2.csv").values.ravel()
    y_test = pd.read_csv(DATA / "y_test_v2.csv").values.ravel()
    for d in (X_train, X_test):
        d.replace([np.inf, -np.inf], np.nan, inplace=True)
        d.fillna(0, inplace=True)
    return X_train, y_train, X_test, y_test


def recall_at_precision(y_true: np.ndarray, y_prob: np.ndarray, min_precision: float):
    p, r, t = precision_recall_curve(y_true, y_prob)
    mask = p[:-1] >= min_precision
    if not mask.any():
        return 0.0, None
    idx = np.argmax(r[:-1][mask])
    chosen = np.where(mask)[0][idx]
    return float(r[:-1][mask][idx]), float(t[chosen])


def main() -> None:
    print("[v2] loading data ...")
    X_train, y_train, X_test, y_test = load()
    pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)

    print(f"[v2] training baseline XGBoost (scale_pos_weight={pos_weight:.2f}) ...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        scale_pos_weight=pos_weight,
        tree_method="hist",
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_prob)
    rec_at_p50, t_at_p50 = recall_at_precision(y_test, y_prob, 0.50)
    rec_at_p40, t_at_p40 = recall_at_precision(y_test, y_prob, 0.40)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "roc_auc": auc,
        "recall_at_precision_0.50": rec_at_p50,
        "threshold_at_precision_0.50": t_at_p50,
        "recall_at_precision_0.40": rec_at_p40,
        "threshold_at_precision_0.40": t_at_p40,
        "confusion_matrix_at_0.5": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "scale_pos_weight": float(pos_weight),
        "n_features": int(X_train.shape[1]),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, y_pred))

    joblib.dump(model, DATA / "modele_xgboost_v2.pkl")
    (DATA / "metrics_xgboost_v2_baseline.json").write_text(json.dumps(metrics, indent=2))
    print("[v2] saved modele_xgboost_v2.pkl and metrics_xgboost_v2_baseline.json")


if __name__ == "__main__":
    main()
