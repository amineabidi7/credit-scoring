"""
app_v2.py
---------
Streamlit dashboard for Credit Scoring v2.

Run:
    streamlit run app_v2.py

v1 features preserved:
  * SHAP waterfall
  * Fairness alert (home_ownership=RENT + REFUSED)
  * Financial simulation card

v2 additions:
  * What-If sliders that live-rescore the same client
  * DiCE counterfactual cards ("here's the shortest path to a YES")
  * RAG justification panel (Markdown letter + citations)
"""
from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_v2 import BUSINESS, PATHS

st.set_page_config(page_title="BankRisk AI v2", page_icon="🏦", layout="wide")

# ----------------------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading model and pipeline ...")
def load_artifacts():
    model_path = Path(PATHS.model_v2) if Path(PATHS.model_v2).exists() else Path(PATHS.model_v2_baseline)
    return {
        "model": joblib.load(model_path),
        "preprocessor": joblib.load(PATHS.preprocessor_v2),
        "features": joblib.load(PATHS.features_v2),
        "threshold": float(joblib.load(PATHS.threshold_v2)) if Path(PATHS.threshold_v2).exists() else 0.5,
    }


try:
    ART = load_artifacts()
except Exception as e:
    st.error(f"Could not load v2 artifacts. Run the pipeline first.\n\n{e}")
    st.stop()


# ----------------------------------------------------------------------------- input form
def user_input() -> dict:
    st.sidebar.title("📋 Loan application")

    st.sidebar.subheader("Financial")
    loan_amnt = st.sidebar.number_input("Loan amount ($)", 1000, 50000, 15000, step=500)
    annual_inc = st.sidebar.number_input("Annual income ($)", 10000, 300000, 60000, step=1000)
    term = st.sidebar.radio("Term (months)", [36, 60], horizontal=True)
    int_rate = st.sidebar.slider("Interest rate (%)", 5.0, 30.0, 12.0, 0.1)
    installment = st.sidebar.number_input("Monthly installment ($)", 0.0, 5000.0, float(loan_amnt * 0.033), step=10.0)
    dti = st.sidebar.slider("Debt-to-income (DTI)", 0.0, 50.0, 15.0, 0.5)

    st.sidebar.subheader("Profile")
    grade = st.sidebar.selectbox("Grade", list("ABCDEFG"), index=1)
    sub_grade = st.sidebar.selectbox("Sub-grade", [f"{grade}{i}" for i in range(1, 6)], index=2)
    home = st.sidebar.selectbox("Home ownership", ["MORTGAGE", "RENT", "OWN"], index=1)
    emp_length = st.sidebar.slider("Employment length (years)", 0, 10, 5)
    purpose = st.sidebar.selectbox("Loan purpose", ["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other"])
    verification = st.sidebar.selectbox("Income verification", ["Verified", "Source Verified", "Not Verified"])
    earliest_cr = st.sidebar.text_input("Earliest credit line", "Jan-2010")
    issue_d = st.sidebar.text_input("Issue date", "Mar-2018")

    st.sidebar.subheader("Credit history")
    open_acc = st.sidebar.number_input("Open accounts", 0, 50, 8)
    total_acc = st.sidebar.number_input("Total accounts", 0, 100, 20)
    revol_bal = st.sidebar.number_input("Revolving balance", 0, 200000, 5000)
    revol_util = st.sidebar.slider("Revolving utilization (%)", 0.0, 200.0, 40.0, 1.0)
    mort_acc = st.sidebar.number_input("Mortgage accounts", 0, 20, 1)
    pub_rec = st.sidebar.number_input("Public records", 0, 20, 0)
    pub_rec_bk = st.sidebar.number_input("Bankruptcies", 0, 10, 0)

    return dict(
        loan_amnt=loan_amnt, term=term, int_rate=int_rate, installment=installment,
        grade=grade, sub_grade=sub_grade, emp_length=emp_length, home_ownership=home,
        annual_inc=annual_inc, verification_status=verification, purpose=purpose,
        dti=dti, earliest_cr_line=earliest_cr, issue_d=issue_d, open_acc=open_acc,
        pub_rec=pub_rec, revol_bal=revol_bal, revol_util=revol_util, total_acc=total_acc,
        mort_acc=mort_acc, pub_rec_bankruptcies=pub_rec_bk, application_type="Individual",
    )


def encode(raw: dict) -> pd.DataFrame:
    from feature_engineering_v2 import add_v2_features
    df = pd.DataFrame([raw])
    df = add_v2_features(df)
    encoded = ART["preprocessor"].transform(df)
    out = pd.DataFrame(encoded, columns=ART["features"]).astype(np.float32)
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out.fillna(0, inplace=True)
    return out


def score(x_encoded: pd.DataFrame) -> float:
    return float(ART["model"].predict_proba(x_encoded)[0, 1])


# ----------------------------------------------------------------------------- UI
st.title("🏦 BankRisk AI v2 — credit decision dashboard")
st.caption(
    "XGBoost v2 · profit-optimal threshold · SHAP per-client · DiCE counterfactuals · "
    "Basel III / GDPR RAG justifications"
)

raw_input = user_input()
go = st.sidebar.button("⚡ COMPUTE DECISION", type="primary", use_container_width=True)

if not go:
    st.info("Fill the application on the left and click **COMPUTE DECISION**.")
    st.stop()

x = encode(raw_input)
prob = score(x)
threshold = ART["threshold"]
decision = "REFUSED" if prob >= threshold else "APPROVED"

# ----------------------------------------------------------------------------- top row: verdict + finance
col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    st.subheader("Verdict")
    (st.error if decision == "REFUSED" else st.success)(f"### {decision}")
    st.metric("Risk score", f"{prob:.1%}", delta=f"threshold {threshold:.1%}", delta_color="inverse")
    st.progress(min(int(prob * 100), 100))
    if raw_input["home_ownership"] == "RENT" and decision == "REFUSED":
        st.warning("⚖️ **Fairness alert** — renter + refused. Manual review recommended.")

with col2:
    st.subheader("Financial impact")
    if decision == "APPROVED":
        gain = raw_input["loan_amnt"] * BUSINESS.interest_rate
        st.write(f"💰 Expected interest income: **+${gain:,.0f}**")
    else:
        avoided = raw_input["loan_amnt"] * BUSINESS.loss_given_default
        st.write(f"🛡️ Loss potentially avoided: **${avoided:,.0f}**")
    st.caption(f"Profit threshold tuned via cost matrix in `config_v2.BUSINESS`.")

with col3:
    st.subheader("Top risk drivers (SHAP)")
    from explain_shap_v2 import explain_client
    shap_result = explain_client(x, top_n=10, return_figure=True)
    st.pyplot(shap_result["figure"])
    plt.close(shap_result["figure"])

st.markdown("---")

# ----------------------------------------------------------------------------- What-If
st.subheader("🔬 What-If simulator")
st.caption("Sliders re-score the same client on the fly.")
wcol1, wcol2, wcol3 = st.columns(3)
with wcol1:
    new_inc = st.slider("Annual income ($)", 10000, 300000, raw_input["annual_inc"], step=1000, key="wi_inc")
with wcol2:
    new_loan = st.slider("Loan amount ($)", 1000, 50000, raw_input["loan_amnt"], step=500, key="wi_loan")
with wcol3:
    new_dti = st.slider("DTI", 0.0, 50.0, float(raw_input["dti"]), step=0.5, key="wi_dti")

what_if_raw = {**raw_input, "annual_inc": new_inc, "loan_amnt": new_loan, "dti": new_dti}
what_if_prob = score(encode(what_if_raw))
wif_dec = "REFUSED" if what_if_prob >= threshold else "APPROVED"
delta = what_if_prob - prob
st.metric(
    "Re-scored risk",
    f"{what_if_prob:.1%} ({wif_dec})",
    delta=f"{delta:+.1%} vs original",
    delta_color="inverse",
)

st.markdown("---")

# ----------------------------------------------------------------------------- Counterfactuals (REFUSED only) + RAG (always)
if decision == "REFUSED":
    cfcol, ragcol = st.columns([1, 2])
    with cfcol:
        st.subheader("🛠️ Path to approval (counterfactuals)")
        try:
            from counterfactuals import recommend
            with st.spinner("Searching minimal edits ..."):
                cfs = recommend(x, n=3, threshold=threshold)
            if not cfs:
                st.info("No realistic edit flips this decision — risk is broadly distributed.")
            for i, cf in enumerate(cfs, 1):
                st.markdown(f"**Option {i}** — new P(default) = `{cf['new_probability']:.1%}`")
                st.write(cf["narrative"])
        except Exception as e:
            st.warning(f"Counterfactuals unavailable: {e}")
else:
    ragcol = st.container()

with ragcol:
    title = "📜 Regulatory justification (Basel III / GDPR)" if decision == "REFUSED" \
        else "📜 Regulatory approval letter (Basel III / GDPR)"
    st.subheader(title)
    try:
        from rag.pipeline import full_decision
        with st.spinner("Retrieving regulation + drafting letter ..."):
            rag_out = full_decision(x, threshold=threshold,
                                    include_counterfactuals=False, include_rag=True)
        rag = rag_out.get("rag", {})
        st.markdown(rag.get("letter", "_(no letter)_"))
        if rag.get("citations"):
            with st.expander("Citations"):
                for c in rag["citations"]:
                    st.write(f"- **{c['source']}** p.{c['page']}")
        if rag.get("cache_usage"):
            st.caption(f"Claude usage: {rag['cache_usage']}")
        if rag_out.get("warnings"):
            for w in rag_out["warnings"]:
                st.caption(f"⚠️ {w}")
    except Exception as e:
        st.error(f"RAG pipeline error: {e}")
