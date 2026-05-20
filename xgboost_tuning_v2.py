"""
xgboost_tuning_v2.py
--------------------
Hyperparameter search for XGBoost v2.

Two strategies, pick with --engine:
  * optuna   (default if installed): Bayesian TPE, ~50 trials, prunable.
  * sklearn:                        RandomizedSearchCV fallback, CV=5.

Scoring: recall at a fixed minimum precision (default 0.50) — i.e. catch as
many defaulters as possible while keeping at most one false alarm per true
hit. Falls back to ROC-AUC if precision floor never reached.

Writes:
  data/modele_xgboost_v2_opti.pkl
  data/tuning_v2_best_params.json
  data/metrics_xgboost_v2_tuned.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from xgboost import XGBClassifier

DATA = Path("data")
MIN_PRECISION = 0.50


def load():
    X_train = pd.read_csv(DATA / "X_train_v2.csv", dtype=np.float32)
    X_test = pd.read_csv(DATA / "X_test_v2.csv", dtype=np.float32)
    y_train = pd.read_csv(DATA / "y_train_v2.csv").values.ravel()
    y_test = pd.read_csv(DATA / "y_test_v2.csv").values.ravel()
    for d in (X_train, X_test):
        d.replace([np.inf, -np.inf], np.nan, inplace=True)
        d.fillna(0, inplace=True)
    return X_train, y_train, X_test, y_test


def recall_at_precision(y_true, y_prob, min_precision=MIN_PRECISION):
    p, r, _ = precision_recall_curve(y_true, y_prob)
    mask = p[:-1] >= min_precision
    if not mask.any():
        return 0.0
    return float(r[:-1][mask].max())


def run_optuna(X_train, y_train, n_trials: int, pos_weight: float):
    import optuna
    from sklearn.model_selection import train_test_split

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 700, step=100),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
            gamma=trial.suggest_float("gamma", 0.0, 0.5),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 5.0),
            scale_pos_weight=pos_weight,
            tree_method="hist",
            eval_metric="auc",
            random_state=42,
            n_jobs=-1,
        )
        model = XGBClassifier(**params)
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
        prob = model.predict_proba(X_val)[:, 1]
        rec = recall_at_precision(y_val, prob, MIN_PRECISION)
        # tie-break by AUC so trials that can't hit precision floor still rank
        return rec + 1e-3 * roc_auc_score(y_val, prob)

    study = optuna.create_study(direction="maximize", study_name="xgb_v2")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def run_sklearn(X_train, y_train, pos_weight: float):
    param_grid = {
        "n_estimators": [200, 300, 500, 700],
        "max_depth": [4, 6, 8, 10],
        "learning_rate": [0.03, 0.05, 0.08, 0.12],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0.0, 0.1, 0.3],
    }
    base = XGBClassifier(
        scale_pos_weight=pos_weight,
        tree_method="hist",
        eval_metric="auc",
        random_state=42,
        n_jobs=1,
    )
    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_grid,
        n_iter=25,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        verbose=2,
        random_state=42,
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    return search.best_params_


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["auto", "optuna", "sklearn"], default="auto")
    parser.add_argument("--trials", type=int, default=40, help="optuna trials")
    args = parser.parse_args()

    print("[v2] loading ...")
    X_train, y_train, X_test, y_test = load()
    pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)
    print(f"[v2] pos_weight={pos_weight:.2f}")

    engine = args.engine
    if engine == "auto":
        try:
            import optuna  # noqa: F401
            engine = "optuna"
        except ImportError:
            engine = "sklearn"
    print(f"[v2] tuning engine: {engine}")

    if engine == "optuna":
        best = run_optuna(X_train, y_train, args.trials, pos_weight)
    else:
        best = run_sklearn(X_train, y_train, pos_weight)
    print(f"[v2] best params: {json.dumps(best, indent=2)}")

    final = XGBClassifier(
        **best,
        scale_pos_weight=pos_weight,
        tree_method="hist",
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )
    final.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    prob = final.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, prob)
    rec_p50 = recall_at_precision(y_test, prob, 0.50)
    rec_p40 = recall_at_precision(y_test, prob, 0.40)
    metrics = {
        "roc_auc": auc,
        "recall_at_precision_0.50": rec_p50,
        "recall_at_precision_0.40": rec_p40,
        "engine": engine,
        "best_params": best,
        "scale_pos_weight": float(pos_weight),
    }
    print(json.dumps(metrics, indent=2))

    joblib.dump(final, DATA / "modele_xgboost_v2_opti.pkl")
    (DATA / "tuning_v2_best_params.json").write_text(json.dumps(best, indent=2))
    (DATA / "metrics_xgboost_v2_tuned.json").write_text(json.dumps(metrics, indent=2))
    print("[v2] saved modele_xgboost_v2_opti.pkl + tuning artifacts.")


if __name__ == "__main__":
    main()
