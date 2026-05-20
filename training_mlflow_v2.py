"""
training_mlflow_v2.py
---------------------
Full MLflow integration for v2.

What v1 missed:
  * v1 logged a single run.
  * v1 didn't log SHAP plots, PR curve, or threshold artifacts.
  * v1 never registered the model.

This script runs a *sweep* of experiments (baseline + tuned) and logs
everything — params, metrics, model, threshold, PR curve, SHAP summary.
The best run by `profit_total_usd` is registered to the MLflow Model
Registry as `credit_scoring_v2` and promoted to Staging.

Usage:
    mlflow ui --backend-store-uri sqlite:///mlflow.db &
    python training_mlflow_v2.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from xgboost import XGBClassifier

from config_v2 import BUSINESS, PATHS

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("Credit_Scoring_v2")

DATA = Path(PATHS.data_dir)
REGISTERED_NAME = "credit_scoring_v2"


def load():
    X_train = pd.read_csv(DATA / "X_train_v2.csv", dtype=np.float32)
    X_test = pd.read_csv(DATA / "X_test_v2.csv", dtype=np.float32)
    y_train = pd.read_csv(DATA / "y_train_v2.csv").values.ravel()
    y_test = pd.read_csv(DATA / "y_test_v2.csv").values.ravel()
    for d in (X_train, X_test):
        d.replace([np.inf, -np.inf], np.nan, inplace=True)
        d.fillna(0, inplace=True)
    return X_train, y_train, X_test, y_test


def find_profit_threshold(y_true, y_prob):
    grid = np.linspace(0.05, 0.95, 91)
    best, best_t = -np.inf, 0.5
    for t in grid:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        profit = (
            tn * BUSINESS.gain_per_good_loan
            + fn * BUSINESS.loss_per_default
            + fp * BUSINESS.opportunity_cost_per_rejection
        )
        if profit > best:
            best, best_t = profit, float(t)
    return best_t, float(best)


def f1_at(y_true, y_prob, t):
    y_pred = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return float(2 * prec * rec / max(prec + rec, 1e-12)), float(prec), float(rec)


def log_pr_curve(y_true, y_prob, out_path: Path):
    p, r, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, p)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR curve (v2)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def log_shap_summary(model, X_sample, out_path: Path):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):
        sv = sv[1]
    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close()


def run_one(run_name: str, params: dict, X_train, y_train, X_test, y_test) -> dict:
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)
        mlflow.log_param("scale_pos_weight", float(pos_weight))

        model = XGBClassifier(
            **params,
            scale_pos_weight=pos_weight,
            tree_method="hist",
            eval_metric="auc",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        y_prob = model.predict_proba(X_test)[:, 1]

        auc = float(roc_auc_score(y_test, y_prob))
        t_profit, max_profit = find_profit_threshold(y_test, y_prob)
        f1, prec, rec = f1_at(y_test, y_prob, t_profit)

        mlflow.log_metrics({
            "roc_auc": auc,
            "profit_total_usd": max_profit,
            "optimal_threshold": t_profit,
            "f1_at_optimal": f1,
            "precision_at_optimal": prec,
            "recall_at_optimal": rec,
        })

        # artifacts
        tmp = Path("/tmp/mlflow_v2")
        tmp.mkdir(exist_ok=True)
        pr_png = tmp / "pr_curve.png"
        shap_png = tmp / "shap_summary.png"
        thr_pkl = tmp / "threshold.pkl"
        log_pr_curve(y_test, y_prob, pr_png)
        log_shap_summary(model, X_test.sample(min(len(X_test), 500), random_state=0), shap_png)
        joblib.dump(t_profit, thr_pkl)
        mlflow.log_artifact(str(pr_png))
        mlflow.log_artifact(str(shap_png))
        mlflow.log_artifact(str(thr_pkl))
        mlflow.sklearn.log_model(model, name="model")

        print(f"[mlflow] {run_name}: AUC={auc:.4f} profit=${max_profit/1e6:.2f}M thr={t_profit:.3f}")
        return {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "roc_auc": auc,
            "profit_total_usd": max_profit,
            "optimal_threshold": t_profit,
        }


def main():
    X_train, y_train, X_test, y_test = load()

    experiments = [
        ("v2_baseline", {
            "n_estimators": 300, "max_depth": 6, "learning_rate": 0.08,
            "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 2,
            "gamma": 0.1,
        }),
        ("v2_deeper", {
            "n_estimators": 500, "max_depth": 8, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3,
            "gamma": 0.2,
        }),
        ("v2_regularized", {
            "n_estimators": 600, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 5,
            "gamma": 0.3, "reg_lambda": 2.0,
        }),
    ]

    # if tuning has already produced best params, append that run too
    tuned_json = DATA / "tuning_v2_best_params.json"
    if tuned_json.exists():
        experiments.append(("v2_tuned", json.loads(tuned_json.read_text())))

    summaries = [run_one(name, p, X_train, y_train, X_test, y_test) for name, p in experiments]
    best = max(summaries, key=lambda s: s["profit_total_usd"])
    print(f"\n[mlflow] BEST run: {best['run_name']} (profit ${best['profit_total_usd']/1e6:.2f}M)")

    # register and stage best
    client = MlflowClient()
    try:
        client.create_registered_model(REGISTERED_NAME)
    except Exception:
        pass
    mv = client.create_model_version(
        name=REGISTERED_NAME,
        source=f"runs:/{best['run_id']}/model",
        run_id=best["run_id"],
    )
    client.transition_model_version_stage(
        name=REGISTERED_NAME, version=mv.version,
        stage="Staging", archive_existing_versions=True,
    )
    print(f"[mlflow] registered {REGISTERED_NAME} v{mv.version} -> Staging")


if __name__ == "__main__":
    main()
