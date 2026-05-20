"""
counterfactuals.py
------------------
DiCE-based counterfactual explanations for refused clients.

Given a client predicted "REFUSED", find the *minimal realistic edits* that
would flip the decision to "APPROVED". Only continuous features the client
can plausibly change are considered:

    annual_inc, loan_amnt, dti, installment, term, emp_length

Categorical features (grade, sub_grade, home_ownership) and one-hot columns
are *frozen* — recommending "change your grade from C to A" is not
actionable.

API:

    suggestions = recommend(client_row, n=3)
    -> list[ {'changes': {...}, 'new_probability': float, 'narrative': str} ]
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config_v2 import PATHS

ACTIONABLE_NUMERIC = [
    "annual_inc",
    "loan_amnt",
    "dti",
    "installment",
    "term",
    "emp_length",
    "loan_to_income",
    "installment_to_income",
    "dti_refined",
]

# friendly label for the narrative
HUMAN_LABEL = {
    "annual_inc": "annual income (USD)",
    "loan_amnt": "loan amount (USD)",
    "dti": "debt-to-income ratio",
    "installment": "monthly installment (USD)",
    "term": "loan term (months)",
    "emp_length": "employment length (years)",
    "loan_to_income": "loan / income ratio",
    "installment_to_income": "monthly installment / income",
    "dti_refined": "refined debt-to-income",
}

_MODEL = None
_FEATURES = None
_DICE = None
_BACKGROUND = None


def _load():
    global _MODEL, _FEATURES, _BACKGROUND
    if _MODEL is None:
        path = PATHS.model_v2 if Path(PATHS.model_v2).exists() else PATHS.model_v2_baseline
        _MODEL = joblib.load(path)
        _FEATURES = joblib.load(PATHS.features_v2)
        # background set for DiCE genetic search — random sample so the
        # value-range bounds cover the full distribution (not just first rows)
        bg = pd.read_csv(Path(PATHS.data_dir) / "X_train_v2.csv", dtype=np.float32)
        bg = bg.sample(n=min(10000, len(bg)), random_state=42).reset_index(drop=True)
        bg.replace([np.inf, -np.inf], np.nan, inplace=True)
        bg.fillna(0, inplace=True)
        _BACKGROUND = bg
    return _MODEL, _FEATURES, _BACKGROUND


def _get_dice():
    """Lazy-init DiCE explainer; raise a helpful error if dice-ml is missing."""
    global _DICE
    if _DICE is not None:
        return _DICE
    try:
        import dice_ml
    except ImportError as e:
        raise RuntimeError(
            "dice-ml is not installed. `pip install dice-ml` to enable counterfactuals."
        ) from e

    model, features, background = _load()
    bg = background.copy()
    bg["target"] = (model.predict_proba(bg)[:, 1] >= 0.5).astype(int)

    actionable = [c for c in ACTIONABLE_NUMERIC if c in features]
    # All 164 columns are numeric (one-hots are 0/1 floats). Declare every
    # feature continuous so DiCE knows their value ranges; the actual edit
    # space is restricted via `features_to_vary` at generate time.
    all_numeric = [c for c in bg.columns if c != "target"]
    d = dice_ml.Data(
        dataframe=bg,
        continuous_features=all_numeric,
        outcome_name="target",
    )
    m = dice_ml.Model(model=model, backend="sklearn")
    _DICE = (
        dice_ml.Dice(d, m, method="genetic"),
        actionable,
    )
    return _DICE


def _make_narrative(original: pd.Series, changes: dict) -> str:
    bits = []
    for feat, new_value in changes.items():
        old = original.get(feat, 0.0)
        delta = new_value - old
        label = HUMAN_LABEL.get(feat, feat)
        direction = "raise" if delta > 0 else "lower"
        bits.append(f"{direction} {label} from {old:.2f} to {new_value:.2f} (Δ {delta:+.2f})")
    return " · ".join(bits) if bits else "no actionable change found"


def recommend(client_row, n: int = 3, threshold: float | None = None) -> list[dict]:
    """
    Generate up to `n` counterfactuals that flip a refused client to approved.
    Returns [] if DiCE can't find any (very high-risk profile).
    """
    model, features, _ = _load()
    dice, actionable = _get_dice()

    if threshold is None:
        from pathlib import Path as _Path
        from config_v2 import PATHS as _PATHS
        _tp = _Path(_PATHS.threshold_v2)
        threshold = float(joblib.load(_tp)) if _tp.exists() else 0.5

    if isinstance(client_row, pd.DataFrame):
        x = client_row[features].astype(np.float32).reset_index(drop=True)
    elif isinstance(client_row, pd.Series):
        x = client_row.to_frame().T[features].astype(np.float32).reset_index(drop=True)
    elif isinstance(client_row, dict):
        x = pd.DataFrame([client_row]).reindex(columns=features, fill_value=0).astype(np.float32)
    else:
        raise TypeError(type(client_row))

    original_prob = float(model.predict_proba(x)[0, 1])
    if original_prob < threshold:
        return [{
            "changes": {},
            "new_probability": original_prob,
            "narrative": "Client already approved at default threshold; no counterfactual needed.",
        }]

    try:
        exp = dice.generate_counterfactuals(
            x,
            total_CFs=n,
            desired_class=0,
            features_to_vary=actionable,
        )
    except Exception as e:  # DiCE is brittle; degrade gracefully
        return [{"changes": {}, "new_probability": original_prob,
                 "narrative": f"counterfactual search failed: {e}"}]

    out: list[dict] = []
    cfs = exp.cf_examples_list[0].final_cfs_df
    if cfs is None or len(cfs) == 0:
        return out

    original = x.iloc[0]
    for _, cf in cfs.iterrows():
        changes = {}
        for f in actionable:
            if abs(cf[f] - original[f]) > 1e-3:
                changes[f] = float(cf[f])
        new_x = original.to_frame().T.copy()
        for f, v in changes.items():
            new_x[f] = v
        new_prob = float(model.predict_proba(new_x[features].astype(np.float32))[0, 1])
        out.append({
            "changes": changes,
            "new_probability": new_prob,
            "narrative": _make_narrative(original, changes),
        })
    return out


def main():
    """Smoke test: pick a high-risk row from the test set, generate CFs."""
    print("[v2] loading test set ...")
    X_test = pd.read_csv(Path(PATHS.data_dir) / "X_test_v2.csv", dtype=np.float32)
    X_test.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_test.fillna(0, inplace=True)

    model, *_ = _load()
    probs = model.predict_proba(X_test)[:, 1]
    high_risk_idx = int(np.argmax(probs))
    print(f"[v2] highest-risk client: index={high_risk_idx} P(default)={probs[high_risk_idx]:.3f}")

    suggestions = recommend(X_test.iloc[[high_risk_idx]], n=3)
    for i, s in enumerate(suggestions, 1):
        print(f"\n--- counterfactual #{i} ---")
        print(f"new P(default): {s['new_probability']:.3f}")
        print(s["narrative"])


if __name__ == "__main__":
    main()
