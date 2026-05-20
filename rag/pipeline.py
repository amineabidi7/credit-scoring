"""
rag/pipeline.py
---------------
End-to-end glue: client_row → SHAP → retrieve → Claude → justification.

This is the function the FastAPI /predict endpoint and the Streamlit UI both
call. Failure modes are downgraded to a structured fallback so the *core*
loan decision is always returned, even when retrieval or Claude is down.

    from rag.pipeline import full_decision
    result = full_decision(client_row, threshold=0.31)
    # -> {decision, probability, threshold, shap_top, counterfactuals,
    #     rag: {letter, citations, cache_usage}, warnings: [...]}
"""
from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib

from config_v2 import PATHS

log = logging.getLogger(__name__)


def _load_threshold() -> float:
    p = Path(PATHS.threshold_v2)
    if p.exists():
        return float(joblib.load(p))
    return 0.5


def full_decision(client_row, threshold: float | None = None,
                  include_counterfactuals: bool = True,
                  include_rag: bool = True) -> dict:
    """
    Returns:
        {
          probability, threshold, decision ('APPROVED'|'REFUSED'),
          shap_top: [{feature, value, shap}, ...],
          counterfactuals: [...],   # only if REFUSED and include_counterfactuals
          rag: {letter, citations, cache_usage},  # only if REFUSED and include_rag
          warnings: [str, ...]      # non-fatal degradations
        }
    """
    from explain_shap_v2 import explain_client

    warnings: list[str] = []
    threshold = threshold if threshold is not None else _load_threshold()

    # --- prediction + SHAP (mandatory) -------------------------------------
    shap_result = explain_client(client_row, top_n=10, return_figure=False)
    prob = shap_result["probability_default"]
    decision = "REFUSED" if prob >= threshold else "APPROVED"
    shap_top = shap_result["top_features"]

    out: dict = {
        "probability": prob,
        "threshold": threshold,
        "decision": decision,
        "shap_top": shap_top,
        "warnings": warnings,
    }

    # --- counterfactuals (REFUSED only — they describe path to approval) ---
    if decision == "REFUSED" and include_counterfactuals:
        try:
            from counterfactuals import recommend
            out["counterfactuals"] = recommend(client_row, n=3, threshold=threshold)
        except Exception as e:
            log.warning("counterfactuals failed: %s", e)
            warnings.append(f"counterfactuals_unavailable: {e}")
            out["counterfactuals"] = []

    # --- RAG justification (both APPROVED and REFUSED) ---------------------
    if include_rag:
        try:
            from rag.retrieve import retrieve_for_features
            from rag.justify import justify

            passages = retrieve_for_features(shap_top[:5], k_per_feature=2)
            if not passages:
                warnings.append("retrieval_empty: no regulatory passages matched.")
                out["rag"] = {
                    "letter": _fallback_letter(prob, threshold, shap_top, decision),
                    "citations": [],
                    "cache_usage": None,
                }
            else:
                out["rag"] = justify(prob, threshold, shap_top, passages, decision)
        except Exception as e:
            log.warning("rag pipeline failed: %s", e)
            warnings.append(f"rag_unavailable: {e}")
            out["rag"] = {
                "letter": _fallback_letter(prob, threshold, shap_top, decision),
                "citations": [],
                "cache_usage": None,
                "error_trace": traceback.format_exc(limit=2),
            }

    return out


def _fallback_letter(prob: float, threshold: float, top: list[dict],
                     decision: str = "REFUSED") -> str:
    """Plain template used when retrieval is empty or Claude is unreachable."""
    drivers = ", ".join(f["feature"] for f in top[:3])
    if decision == "REFUSED":
        return (
            f"## Loan decision: REFUSED\n\n"
            f"Your application was assessed by our automated credit scoring system. "
            f"The model returned an elevated risk score ({prob:.2f}) above the "
            f"approval threshold ({threshold:.2f}).\n\n"
            f"The main factors that drove this decision were: {drivers}.\n\n"
            f"### Your rights\n"
            f"You have the right to request a human review of this decision. "
            f"Please contact our credit team to initiate the review."
        )
    return (
        f"## Loan decision: APPROVED\n\n"
        f"Your application was assessed by our automated credit scoring system. "
        f"The model returned a low risk score ({prob:.2f}), below the "
        f"approval threshold ({threshold:.2f}).\n\n"
        f"The main factors supporting this approval were: {drivers}.\n\n"
        f"### Your rights\n"
        f"This decision was assisted by automated processing. You have the right "
        f"to request information about the logic involved. Please contact our "
        f"credit team for any clarification."
    )


def main():
    """Smoke test against test set."""
    import numpy as np
    import pandas as pd

    X_test = pd.read_csv(Path(PATHS.data_dir) / "X_test_v2.csv", dtype=np.float32, nrows=200)
    X_test.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_test.fillna(0, inplace=True)

    result = full_decision(X_test.iloc[[0]], include_rag=False, include_counterfactuals=False)
    print(f"decision={result['decision']} prob={result['probability']:.3f}")
    for f in result["shap_top"][:5]:
        print(f"  {f['feature']:40s} shap={f['shap']:+.4f}")


if __name__ == "__main__":
    main()
