"""
rag/retrieve.py
---------------
SHAP-feature → semantic query → top-k passage retrieval.

Each engineered feature has a hand-curated regulatory query — the kind of
phrase that should match Basel III articles on creditworthiness or GDPR
articles on automated decisions.

Public API:
    passages = retrieve_for_features(top_features, k_per_feature=2)
    passages = retrieve(query, k=3)
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_v2 import PATHS

COLLECTION = "regulatory_v2"

# Map column prefixes -> the natural-language idea we want to look up.
# Order matters: first matching prefix wins.
FEATURE_QUERIES: list[tuple[str, str]] = [
    ("num__dti", "high debt-to-income ratio creditworthiness assessment Basel III"),
    ("num__dti_refined", "borrower indebtedness ratio loan affordability assessment"),
    ("num__loan_to_income", "loan-to-income limit responsible lending creditworthiness"),
    ("num__installment_to_income", "repayment capacity affordability assessment installment"),
    ("num__revol_util", "revolving credit utilisation risk indicator"),
    ("num__revol_util_norm", "revolving credit utilisation risk indicator"),
    ("num__annual_inc", "income verification creditworthiness lending decision"),
    ("num__emp_length", "employment stability creditworthiness assessment"),
    ("num__credit_history_months", "credit history length scoring criteria"),
    ("num__earliest_cr_line_age_years", "credit history length scoring criteria"),
    ("num__pub_rec", "public records bankruptcy adverse credit history"),
    ("num__pub_rec_bankruptcies", "public records bankruptcy adverse credit history"),
    ("num__int_rate", "interest rate risk-based pricing regulation"),
    ("num__loan_amnt", "loan amount affordability assessment"),
    ("num__term", "loan term maturity risk regulation"),
    ("num__open_acc", "number of open credit lines risk indicator"),
    ("num__mort_acc", "mortgage exposure credit risk"),
    ("cat__grade", "internal credit rating PD bucket Basel"),
    ("cat__sub_grade", "internal credit rating PD bucket Basel"),
    ("cat__home_ownership", "borrower residential status creditworthiness GDPR fairness"),
    ("cat__purpose", "loan purpose creditworthiness assessment"),
    ("cat__verification_status", "income verification creditworthiness lending"),
]

DEFAULT_QUERY = "creditworthiness assessment automated decision making Article 22 GDPR Basel III"


def _feature_to_query(feature_name: str) -> str:
    for prefix, q in FEATURE_QUERIES:
        if feature_name.startswith(prefix):
            return q
    return DEFAULT_QUERY


@lru_cache(maxsize=1)
def _get_collection():
    try:
        import chromadb
        from chromadb.utils import embedding_functions
    except ImportError as e:
        raise RuntimeError("chromadb not installed.") from e

    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=PATHS.chroma_dir)
    return client.get_collection(COLLECTION, embedding_function=embedder)


def retrieve(query: str, k: int = 3) -> list[dict]:
    collection = _get_collection()
    res = collection.query(query_texts=[query], n_results=k)
    out = []
    for doc, meta, dist in zip(
        res["documents"][0],
        res["metadatas"][0],
        res["distances"][0],
    ):
        out.append({
            "text": doc,
            "source": meta.get("source"),
            "page": meta.get("page"),
            "chunk_id": meta.get("chunk_id"),
            "distance": float(dist),
            "query": query,
        })
    return out


def retrieve_for_features(top_features: list[dict], k_per_feature: int = 2) -> list[dict]:
    """top_features: list of {'feature': str, 'shap': float, 'value': float}."""
    seen_chunks: set[int] = set()
    all_passages: list[dict] = []
    for feat in top_features:
        q = _feature_to_query(feat["feature"])
        for p in retrieve(q, k=k_per_feature):
            cid = p["chunk_id"]
            if cid in seen_chunks:
                continue
            seen_chunks.add(cid)
            p["triggered_by_feature"] = feat["feature"]
            p["shap_contribution"] = feat["shap"]
            all_passages.append(p)
    return all_passages


def main():
    """Smoke test: retrieve for a fake top-feature list."""
    fake_top = [
        {"feature": "num__dti_refined", "shap": 0.42, "value": 35.0},
        {"feature": "num__loan_to_income", "shap": 0.31, "value": 0.6},
        {"feature": "cat__home_ownership_RENT", "shap": 0.18, "value": 1.0},
    ]
    passages = retrieve_for_features(fake_top, k_per_feature=2)
    for i, p in enumerate(passages, 1):
        print(f"\n[{i}] {p['source']} p.{p['page']}  (feature: {p['triggered_by_feature']})")
        print(p["text"][:300].replace("\n", " "), "...")


if __name__ == "__main__":
    main()
