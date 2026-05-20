"""
Pick two operating thresholds on the model:
  * F1-optimal      (ignores money)
  * Profit-optimal  (uses cost matrix from config.BUSINESS)

The profit threshold becomes the production cutoff, saved as both a pickle
(sklearn-style) and a JSON (FastAPI / Streamlit / Docker).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # headless: still works in Docker / CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

from config import BUSINESS, PATHS

DATA = Path(PATHS.data_dir)


def load():
    X_test = pd.read_csv(DATA / "X_test.csv", dtype=np.float32)
    y_test = pd.read_csv(DATA / "y_test.csv").values.ravel()
    X_test.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_test.fillna(0, inplace=True)
    model = joblib.load(PATHS.model if Path(PATHS.model).exists() else PATHS.model_baseline)
    return model, X_test, y_test


def f1_optimal(precision, recall, thresholds):
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    idx = int(np.nanargmax(f1))
    return float(thresholds[idx]), float(f1[idx]), float(precision[idx]), float(recall[idx])


def profit_curve(y_true, y_prob):
    thresholds = np.linspace(0.01, 0.99, 99)
    profits = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        profit = (
            tn * BUSINESS.gain_per_good_loan
            + fn * BUSINESS.loss_per_default
            + fp * BUSINESS.opportunity_cost_per_rejection
        )
        profits.append(profit)
    profits = np.array(profits)
    best_idx = int(np.argmax(profits))
    return thresholds, profits, float(thresholds[best_idx]), float(profits[best_idx])


def scenario_report(y_true, y_prob, t, label):
    y_pred = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    profit = (
        tn * BUSINESS.gain_per_good_loan
        + fn * BUSINESS.loss_per_default
        + fp * BUSINESS.opportunity_cost_per_rejection
    )
    return {
        "label": label,
        "threshold": float(t),
        "recall": float(rec),
        "precision": float(prec),
        "defaults_caught": int(tp),
        "defaults_missed_FN": int(fn),
        "good_clients_rejected_FP": int(fp),
        "profit_total_usd": float(profit),
    }


def main():
    print("loading model + test data ...")
    model, X_test, y_test = load()
    y_prob = model.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
    t_f1, f1, p_at_f1, r_at_f1 = f1_optimal(precision, recall, thresholds)
    t_grid, profits, t_profit, max_profit = profit_curve(y_test, y_prob)

    report = {
        "config": {
            "avg_loan": BUSINESS.avg_loan,
            "interest_rate": BUSINESS.interest_rate,
            "loss_given_default": BUSINESS.loss_given_default,
        },
        "f1_optimal": {
            "threshold": t_f1, "f1": f1,
            "precision": p_at_f1, "recall": r_at_f1,
        },
        "profit_optimal": {
            "threshold": t_profit,
            "max_profit_usd": max_profit,
        },
        "scenarios": [
            scenario_report(y_test, y_prob, 0.50, "Standard (0.50)"),
            scenario_report(y_test, y_prob, t_f1, f"F1-optimal ({t_f1:.3f})"),
            scenario_report(y_test, y_prob, t_profit, f"Profit-optimal ({t_profit:.3f})"),
        ],
        "production_threshold": t_profit,
    }
    print(json.dumps(report, indent=2))

    # PR + profit curves -----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(recall, precision, label="PR curve")
    axes[0].scatter([r_at_f1], [p_at_f1], color="red", label=f"F1-opt @ {t_f1:.2f}")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(t_grid, profits / 1e6, color="green", label="Profit (M$)")
    axes[1].axvline(t_profit, color="red", linestyle="--", label=f"Max @ {t_profit:.2f}")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("Profit (millions USD)")
    axes[1].set_title("Profit vs threshold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    out_png = DATA / "threshold_curves.png"
    fig.savefig(out_png, dpi=120)
    print(f"curves -> {out_png}")

    joblib.dump(t_profit, PATHS.threshold)
    Path(PATHS.threshold_json).write_text(json.dumps(report, indent=2))
    print(f"production threshold (profit-optimal) = {t_profit:.4f}")
    print(f"saved {PATHS.threshold} and {PATHS.threshold_json}")


if __name__ == "__main__":
    main()
