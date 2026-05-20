"""
rag/justify.py
--------------
Claude-generated, citation-bearing refusal letter.

Inputs:
  * client_features  : per-client top SHAP features + their values
  * passages         : retrieved regulatory passages (rag/retrieve.py)
  * probability      : model's P(default)
  * threshold        : decision cutoff

Output:
  * letter           : Markdown text with inline citations like (Basel III, p.42)
  * citations        : structured [{source, page}, ...] used by the letter

Prompt caching: the (long, static) regulatory context block is sent with
`cache_control: ephemeral` so re-running for many clients in a batch only
pays full price on the first call. The (short, dynamic) per-client block is
appended after the cache breakpoint.
"""
from __future__ import annotations

import json
import os
from datetime import date
from typing import Optional

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
MAX_TOKENS = int(os.getenv("CLAUDE_MAX_TOKENS", "900"))

SYSTEM_PROMPT = """You are a credit risk compliance officer at a European retail bank.

You write *decision letters* for loan applicants — refusal letters when the
model denies the application, approval letters when it accepts. Your job is
to make every letter:
  1. legally defensible under Basel III and GDPR Article 22 (right to
     human review of automated decisions),
  2. understandable to a non-technical applicant,
  3. anchored in the regulatory passages provided — every regulatory claim
     must cite (source, page).

Hard rules:
  * Refer to model probabilities as "risk score" (elevated for refusals, low
    for approvals), never raw decimals.
  * Cite passages using the format (source, p.<page>). Never invent citations.
  * Mention the applicant's right to request human review for refusals;
    for approvals, mention the right to information about the automated
    processing if the passages support it.
  * Do not use the applicant's race, gender, or any protected attribute.
  * If the retrieved passages do not support a point, say so plainly rather
    than fabricating a regulation.
  * All monetary amounts are in US dollars ($). Never use £, €, or any other
    currency symbol. Use the dataset's raw numeric values without converting.
  * Use the letter date supplied in the prompt. Do not invent a date.
"""


def _build_messages(
    probability: float,
    threshold: float,
    top_features: list[dict],
    passages: list[dict],
    decision: str = "REFUSED",
) -> list[dict]:
    # Cached context block: the regulatory passages (longest, most reusable).
    passages_block_lines = []
    for i, p in enumerate(passages, 1):
        passages_block_lines.append(
            f"[{i}] source={p['source']} page={p['page']}\n{p['text'].strip()}\n"
        )
    passages_block = "\n".join(passages_block_lines) or "(no passages retrieved)"

    # Per-client block (dynamic, NOT cached).
    feature_lines = []
    for f in top_features[:8]:
        sign = "increased" if f["shap"] > 0 else "decreased"
        feature_lines.append(
            f"  - {f['feature']}: value={f['value']:.3f} ({sign} risk by {abs(f['shap']):.3f})"
        )
    features_block = "\n".join(feature_lines) or "(no features provided)"

    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "## Regulatory context\n"
                        "Use only the passages below to justify regulatory points. "
                        "Cite as (source, p.<page>).\n\n"
                        + passages_block
                    ),
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": (
                        "## Applicant decision\n"
                        f"- Letter date: {date.today().isoformat()}\n"
                        f"- Currency: USD ($)\n"
                        f"- Predicted default probability: {probability:.3f}\n"
                        f"- Decision threshold: {threshold:.3f}\n"
                        f"- Decision: {decision}\n\n"
                        f"## Top {'risk' if decision == 'REFUSED' else 'decision'} drivers (SHAP)\n"
                        f"{features_block}\n\n"
                        f"Write the {'refusal' if decision == 'REFUSED' else 'approval'} "
                        "letter in English, ~250 words, Markdown. Use the letter "
                        "date above as the document date. All monetary amounts "
                        "in USD with the $ symbol. End with a 'Your rights' "
                        "section citing GDPR Article 22 if the passages support it."
                    ),
                },
            ],
        }
    ]


def justify(
    probability: float,
    threshold: float,
    top_features: list[dict],
    passages: list[dict],
    decision: str = "REFUSED",
) -> dict:
    """Call Claude and return {letter, citations, cache_usage}."""
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("anthropic SDK not installed. `pip install anthropic`") from e

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY not set in environment.")

    client = anthropic.Anthropic()
    messages = _build_messages(probability, threshold, top_features, passages, decision)

    resp = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    letter = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    citations = [{"source": p["source"], "page": p["page"]} for p in passages]
    usage = getattr(resp, "usage", None)
    cache_usage = {
        "input_tokens": getattr(usage, "input_tokens", None),
        "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
        "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
    } if usage else None

    return {"letter": letter, "citations": citations, "cache_usage": cache_usage}


def main():
    """Smoke test using fake inputs (no Claude call required to dry-run prompt)."""
    fake_features = [
        {"feature": "num__dti_refined", "shap": 0.42, "value": 35.0},
        {"feature": "num__loan_to_income", "shap": 0.31, "value": 0.6},
    ]
    fake_passages = [
        {"source": "basel_iii.pdf", "page": 42,
         "text": "Institutions shall assess creditworthiness based on the borrower's "
                 "income and debt levels prior to granting consumer credit."},
        {"source": "gdpr.pdf", "page": 27,
         "text": "The data subject shall have the right not to be subject to a "
                 "decision based solely on automated processing (Article 22)."},
    ]
    msgs = _build_messages(0.73, 0.31, fake_features, fake_passages)
    print(json.dumps(msgs, indent=2)[:1500], "...")
    print("\n[justify] dry run only — set ANTHROPIC_API_KEY and call justify() to send.")


if __name__ == "__main__":
    main()
