import os
import numpy as np
from sentence_transformers import CrossEncoder
from app.config import settings
from app.db import find_similar_claims_other_sources, save_verification

_nli_model: CrossEncoder | None = None
LABEL_MAPPING = ["contradiction", "entailment", "neutral"]


def get_nli_model() -> CrossEncoder:
    """Lazy-load the DeBERTa-v3 NLI cross-encoder model once."""
    global _nli_model
    if _nli_model is None:
        if settings.api_status()["hugging_face"]:
            os.environ.setdefault("HF_TOKEN", settings.HF_TOKEN)
        _nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-small")
    return _nli_model


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


def score_claim_pair(claim_a: str, claim_b: str) -> dict:
    """Score two claims using the NLI Cross-Encoder and return verdict + probabilities."""
    nli = get_nli_model()
    raw_scores = nli.predict([(claim_a, claim_b)])[0]
    probs = _softmax(np.asarray(raw_scores, dtype=float))
    p_contra, p_entail, p_neutral = float(probs[0]), float(probs[1]), float(probs[2])

    if p_contra >= 0.55:
        verdict = "contradictory"
    elif p_entail >= 0.55:
        verdict = "corroborated"
    else:
        verdict = "neutral"

    return {
        "verdict": verdict,
        "contradiction_score": p_contra,
        "entailment_score": p_entail,
        "neutral_score": p_neutral,
    }


def cross_verify_claims(job_id: str, stored_claims: list[dict], llm_explainer=None) -> dict:
    """
    Compare each claim against top semantically similar claims from OTHER sources
    stored in PostgreSQL pgvector, classify NLI relationships, and persist results.
    """
    if not stored_claims:
        return {"corroborated": [], "contradictions": []}

    checked_pairs: set[tuple[int, int]] = set()
    corroborated: list[dict] = []
    contradictions: list[dict] = []

    for claim in stored_claims:
        neighbors = find_similar_claims_other_sources(
            job_id=job_id,
            source_id=claim["source_id"],
            embedding=claim["embedding"],
            limit=3,
        )
        for nb in neighbors:
            if nb["similarity"] < 0.45:
                continue

            pair_key = tuple(sorted([claim["id"], nb["id"]]))
            if pair_key in checked_pairs:
                continue
            checked_pairs.add(pair_key)

            scores = score_claim_pair(claim["claim_text"], nb["claim_text"])
            verdict = scores["verdict"]
            explanation = ""

            if verdict == "contradictory":
                if llm_explainer:
                    try:
                        explanation = llm_explainer(claim["claim_text"], nb["claim_text"])
                    except Exception:
                        explanation = "Conflicting claims detected across independent sources."
                contradictions.append(
                    {
                        "claim_a": claim["claim_text"],
                        "source_a": claim["source_url"],
                        "claim_b": nb["claim_text"],
                        "source_b": nb["source_url"],
                        "contradiction_score": round(scores["contradiction_score"], 3),
                        "explanation": explanation,
                    }
                )
            elif verdict == "corroborated":
                explanation = "Supported by independent sources."
                corroborated.append(
                    {
                        "claim_a": claim["claim_text"],
                        "source_a": claim["source_url"],
                        "claim_b": nb["claim_text"],
                        "source_b": nb["source_url"],
                        "entailment_score": round(scores["entailment_score"], 3),
                    }
                )

            save_verification(
                job_id=job_id,
                claim_a_id=claim["id"],
                claim_b_id=nb["id"],
                verdict=verdict,
                entailment_score=scores["entailment_score"],
                contradiction_score=scores["contradiction_score"],
                neutral_score=scores["neutral_score"],
                explanation=explanation,
            )

    return {"corroborated": corroborated, "contradictions": contradictions}
