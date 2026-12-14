from pydantic import BaseModel, Field
from app.agents.llm import extract_text_response, invoke_llm


class ExtractedClaim(BaseModel):
    claim_text: str = Field(description="Single concise, self-contained factual finding or statistic")
    topic_tag: str = Field(description="Short 1-3 word topic label")


class ClaimList(BaseModel):
    claims: list[ExtractedClaim] = Field(description="Up to 5 key factual claims from the text")


def extract_claims_from_source(objective: str, source_title: str, raw_content: str) -> list[dict]:
    """Extract up to 5 atomic, verifiable factual claims from a source document."""
    prompt = f"""Extract up to 5 concrete, verifiable factual claims relevant to the research objective.
Avoid vague opinions; preserve quantitative metrics, dates, or clear empirical conclusions when present.

Research Objective: {objective}
Source Title: {source_title}
Content:
{raw_content[:4000]}
"""
    try:
        res: ClaimList = invoke_llm(prompt, schema=ClaimList, temperature=0.0)
        return [{"claim_text": c.claim_text, "topic_tag": c.topic_tag} for c in res.claims]
    except Exception:
        return []


def explain_contradiction(claim_a: str, claim_b: str) -> str:
    """Ask the LLM to concisely explain why two NLI-flagged claims disagree."""
    prompt = f"""Two research sources appear to contradict each other. In 1-2 sentences, explain the exact conflict (e.g., differing metrics, populations, timeframes, or conclusions):
Claim A: {claim_a}
Claim B: {claim_b}
"""
    response = invoke_llm(prompt, temperature=0.1)
    return extract_text_response(response.content)
