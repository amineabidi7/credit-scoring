"""
explain_shap_v2.py
------------------
Per-client SHAP explanations for the XGBoost v2 model.

Provides a single reusable function:

    explain_client(client_row, top_n=8) -> dict

returning the prediction, top contributing features (signed), and the
matplotlib waterfall figure ready to render in Streamlit or save to disk.

Used by:
  * app.py / app_v2 (Streamlit "why" panel)
  * api/main.py     (returns shap_top in /predict response)
  * rag/retrieve.py (turns top features into semantic queries)

Fix vs v1: v1 explain_shap.py had a typo `shap.shap_valeus` and only ran
LinearExplainer on the logistic baseline. v2 uses TreeExplainer on the
boosted model (faster + exact).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config_v2 import PATHS

_MODEL = None
_EXPLAINER = None
_FEATURES: Optional[list[str]] = None


def _load():
    global _MODEL, _EXPLAINER, _FEATURES
    if _MODEL is None:
        path = PATHS.model_v2 if Path(PATHS.model_v2).exists() else PATHS.model_v2_baseline
        _MODEL = joblib.load(path)
        _FEATURES = joblib.load(PATHS.features_v2)
        _EXPLAINER = shap.TreeExplainer(_MODEL)
    return _MODEL, _EXPLAINER, _FEATURES


def _as_dataframe(client_row) -> pd.DataFrame:
    _, _, features = _load()
    if isinstance(client_row, pd.DataFrame):
        return client_row[features].astype(np.float32)
    if isinstance(client_row, pd.Series):
        return client_row.to_frame().T[features].astype(np.float32)
    if isinstance(client_row, dict):
        return pd.DataFrame([client_row]).reindex(columns=features, fill_value=0).astype(np.float32)
    raise TypeError(f"Unsupported client_row type: {type(client_row)}")


def explain_client(
    client_row,
    top_n: int = 8,
    return_figure: bool = True,
) -> dict:
    """Explain one client. Pure function — safe to call from FastAPI."""
    model, explainer, features = _load()
    X = _as_dataframe(client_row)

    prob = float(model.predict_proba(X)[0, 1])
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):  # legacy SHAP returning [class0, class1]
        shap_values = shap_values[1]
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.array(base_value).ravel()[-1])

    contributions = pd.DataFrame({
        "feature": features,
        "value": X.iloc[0].values,
        "shap": shap_values[0],
    })
    contributions["abs"] = contributions["shap"].abs()
    top = (
        contributions.sort_values("abs", ascending=False)
        .head(top_n)
        .drop(columns=["abs"])
        .to_dict("records")
    )

    fig = None
    if return_figure:
        fig, ax = plt.subplots(figsize=(10, 6))
        explanation = shap.Explanation(
            values=shap_values[0],
            base_values=base_value,
            data=X.iloc[0].values,
            feature_names=features,
        )
        shap.plots.waterfall(explanation, max_display=top_n + 2, show=False)
        fig = plt.gcf()

    return {
        "probability_default": prob,
        "base_value": float(base_value),
        "top_features": top,
        "figure": fig,
    }


def explain_client_id(client_id: int, top_n: int = 8) -> dict:
    """Convenience: explain a row from X_test_v2.csv by integer index."""
    X_test = pd.read_csv(Path(PATHS.data_dir) / "X_test_v2.csv", dtype=np.float32)
    X_test.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_test.fillna(0, inplace=True)
    return explain_client(X_test.iloc[[client_id]], top_n=top_n)


def main():
    # quick smoke test on test set: explain first 3 rows, save waterfall plots.
    out_dir = Path(PATHS.data_dir) / "shap_v2_examples"
    out_dir.mkdir(exist_ok=True)
    for i in range(3):
        result = explain_client_id(i, top_n=10)
        result["figure"].savefig(out_dir / f"waterfall_client_{i}.png", dpi=110, bbox_inches="tight")
        plt.close(result["figure"])
        print(f"client {i}: P(default)={result['probability_default']:.3f}")
        for f in result["top_features"]:
            sign = "+" if f["shap"] > 0 else "-"
            print(f"   {sign} {f['feature']:40s}  shap={f['shap']:+.4f}  value={f['value']:.3f}")
    print(f"[v2] waterfall plots -> {out_dir}/")


if __name__ == "__main__":
    main()
