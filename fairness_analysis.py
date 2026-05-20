"""
Audit d'équité sur le modèle XGBoost.

Mesure le taux de rejet et le taux de faux positifs par groupe
home_ownership (MORTGAGE, RENT, OWN) avec fairlearn.

    python fairness_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, count, false_positive_rate, selection_rate

from config import PATHS


def main() -> None:
    data_dir = Path(PATHS.data_dir)

    X_test = pd.read_csv(data_dir / "X_test.csv", dtype=np.float32)
    y_test = pd.read_csv(data_dir / "y_test.csv").values.ravel()
    X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

    model_path = Path(PATHS.model) if Path(PATHS.model).exists() else Path(PATHS.model_baseline)
    model = joblib.load(model_path)
    threshold = float(joblib.load(PATHS.threshold))
    print(f"Modèle: {model_path.name} | seuil: {threshold:.3f}")

    # Reconstituer le statut de propriété à partir des one-hots
    home_cols = [c for c in X_test.columns if "home_ownership" in c]
    X_test["status"] = (
        X_test[home_cols].idxmax(axis=1).str.replace("home_ownership_", "")
    )

    main_groups = ["MORTGAGE", "RENT", "OWN"]
    mask = X_test["status"].isin(main_groups)
    X_test = X_test[mask]
    y_test = y_test[mask]
    print("\nRépartition des clients testés :")
    print(X_test["status"].value_counts())

    X_for_pred = X_test.drop(columns=["status"])
    y_prob = model.predict_proba(X_for_pred)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "Taux de rejet": selection_rate,
        "Taux d'erreur sur les honnêtes (FPR)": false_positive_rate,
        "N clients": count,
    }
    frame = MetricFrame(
        metrics=metrics,
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=X_test["status"],
    )

    print("\nRésultats par groupe :")
    print(frame.by_group)

    fig, ax = plt.subplots(figsize=(12, 6))
    frame.by_group[["Taux de rejet", "Taux d'erreur sur les honnêtes (FPR)"]].plot(
        kind="bar",
        ax=ax,
        color=["#3498db", "#e74c3c"],
        edgecolor="black",
    )
    ax.set_title("Audit d'équité — taux de rejet et FPR par statut résidentiel")
    ax.set_xlabel("Statut résidentiel")
    ax.set_ylabel("Pourcentage")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend(loc="upper right")
    fig.tight_layout()

    out = data_dir / "fairness_audit.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"\nGraphique sauvegardé : {out}")


if __name__ == "__main__":
    main()
