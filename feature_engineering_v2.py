"""
feature_engineering_v2.py
-------------------------
Credit Scoring v2 — domain-driven feature engineering.

Adds on top of v1:
  * Financial ratios   : loan_to_income, installment_to_income, dti_refined, revol_util_norm
  * Interactions       : grade x term, purpose x home_ownership, sub_grade rank
  * Temporal           : credit_history_length (months), earliest_cr_line_age (years)

Pipeline (sklearn ColumnTransformer + OneHotEncoder) is fitted on train and
persisted, so inference (FastAPI/Streamlit) re-uses the exact same transforms.

Outputs (in data/):
  X_train_v2.csv, X_test_v2.csv, y_train_v2.csv, y_test_v2.csv
  features_v2.pkl          -> list[str]   (final column order after encoding)
  preprocessor_v2.pkl      -> sklearn ColumnTransformer (fitted)
  raw_schema_v2.pkl        -> dict        (raw col -> dtype, used by API)
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = Path("data")
RAW_FILE = DATA_DIR / "lending_club_cleaned.csv"

KEEP_COLS = [
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status",
    "purpose", "dti", "earliest_cr_line", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc", "mort_acc",
    "pub_rec_bankruptcies", "application_type", "issue_d", "target",
]

EMP_MAP = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
    "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9,
    "10+ years": 10,
}

GRADE_RANK = {g: i for i, g in enumerate("ABCDEFG", start=1)}


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[[c for c in KEEP_COLS if c in df.columns]].copy()
    df["mort_acc"] = df["mort_acc"].fillna(0)
    df["pub_rec_bankruptcies"] = df["pub_rec_bankruptcies"].fillna(0)
    df = df.dropna(subset=["revol_util", "dti"])
    df["emp_length"] = (
        df["emp_length"].fillna("< 1 year").str.strip().replace(EMP_MAP)
    )
    df["emp_length"] = pd.to_numeric(df["emp_length"], errors="coerce").fillna(0)
    df["term"] = df["term"].astype(str).str.extract(r"(\d+)").astype(int)
    return df


def add_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- financial ratios --------------------------------------------------
    inc = df["annual_inc"].replace(0, np.nan)
    df["loan_to_income"] = (df["loan_amnt"] / inc).fillna(0).clip(0, 50)
    df["installment_to_income"] = (
        (df["installment"] * 12) / inc
    ).fillna(0).clip(0, 50)
    # dti refined: combine reported dti with our installment-derived ratio
    df["dti_refined"] = (df["dti"] + 100 * df["installment_to_income"]) / 2
    df["revol_util_norm"] = (df["revol_util"] / 100).clip(0, 5)

    # --- temporal ----------------------------------------------------------
    issue = pd.to_datetime(df.get("issue_d"), format="%b-%Y", errors="coerce")
    earliest = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    # fall back to "today" if issue_d missing so older raw exports still work
    reference = issue.fillna(pd.Timestamp("2018-12-31"))
    df["credit_history_months"] = (
        (reference - earliest).dt.days / 30.44
    ).fillna(0).clip(0, 1200)
    df["earliest_cr_line_age_years"] = df["credit_history_months"] / 12

    # --- interactions (encoded as strings, then one-hot'd later) -----------
    df["grade_rank"] = df["grade"].map(GRADE_RANK).fillna(0)
    df["grade_x_term"] = df["grade"].astype(str) + "_" + df["term"].astype(str)
    df["purpose_x_home"] = (
        df["purpose"].astype(str) + "_" + df["home_ownership"].astype(str)
    )

    # drop raw date columns and the now-redundant raw grade letter we keep
    # the grade column itself for the one-hot, but drop earliest_cr_line/issue_d
    df = df.drop(columns=[c for c in ("earliest_cr_line", "issue_d") if c in df.columns])
    return df


NUMERIC_COLS = [
    "loan_amnt", "term", "int_rate", "installment", "emp_length",
    "annual_inc", "dti", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "mort_acc", "pub_rec_bankruptcies",
    # v2 numerics
    "loan_to_income", "installment_to_income", "dti_refined",
    "revol_util_norm", "credit_history_months", "earliest_cr_line_age_years",
    "grade_rank",
]

CATEGORICAL_COLS = [
    "grade", "sub_grade", "home_ownership", "verification_status",
    "purpose", "application_type",
    # v2 interactions
    "grade_x_term", "purpose_x_home",
]


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: pass-through numerics, one-hot encode categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def main() -> None:
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"{RAW_FILE} not found. Run load_data.py first (v1 cleaned dump)."
        )

    print(f"[v2] loading {RAW_FILE} ...")
    df = pd.read_csv(RAW_FILE, low_memory=False)
    print(f"[v2] raw rows: {len(df):,}")

    df = basic_clean(df)
    df = add_v2_features(df)
    print(f"[v2] post-FE rows: {len(df):,} cols: {df.shape[1]}")

    y = df["target"].astype(int)
    X_raw = df.drop(columns=["target"])

    pre = build_preprocessor()
    print("[v2] fitting preprocessor on full data, then splitting ...")
    # split BEFORE fit to avoid leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    pre.fit(X_train_raw)
    X_train = pre.transform(X_train_raw)
    X_test = pre.transform(X_test_raw)
    feature_names = pre.get_feature_names_out().tolist()
    print(f"[v2] feature count after encoding: {len(feature_names)}")

    X_train_df = pd.DataFrame(X_train, columns=feature_names).astype(np.float32)
    X_test_df = pd.DataFrame(X_test, columns=feature_names).astype(np.float32)

    DATA_DIR.mkdir(exist_ok=True)
    X_train_df.to_csv(DATA_DIR / "X_train_v2.csv", index=False)
    X_test_df.to_csv(DATA_DIR / "X_test_v2.csv", index=False)
    pd.DataFrame({"target": y_train.values}).to_csv(DATA_DIR / "y_train_v2.csv", index=False)
    pd.DataFrame({"target": y_test.values}).to_csv(DATA_DIR / "y_test_v2.csv", index=False)

    joblib.dump(feature_names, DATA_DIR / "features_v2.pkl")
    joblib.dump(pre, DATA_DIR / "preprocessor_v2.pkl")
    joblib.dump(
        {c: str(X_raw[c].dtype) for c in X_raw.columns},
        DATA_DIR / "raw_schema_v2.pkl",
    )
    print("[v2] saved features_v2.pkl, preprocessor_v2.pkl, raw_schema_v2.pkl")
    print("[v2] done.")


if __name__ == "__main__":
    main()
