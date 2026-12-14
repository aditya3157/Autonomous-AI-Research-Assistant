from app.agents.llm import extract_text_response, invoke_llm


def synthesize_report(
    objective: str,
    sources: list[dict],
    claims_with_sources: list[dict],
    verification_summary: dict,
    feedback: str = "",
) -> str:
    """Generate a structured Markdown research report with inline citations and conflict analysis."""
    source_index = {s["id"]: i + 1 for i, s in enumerate(sources)}
    bibliography = "\n".join(
        [
            f"[{i + 1}] {s['title']} ({s['source_type']}, credibility: {s['credibility_score']}) - {s['url']}"
            for i, s in enumerate(sources)
        ]
    ) or "No sources collected."

    claims_text = "\n".join(
        [f"- [{source_index.get(c['source_id'], '?')}] {c['claim_text']}" for c in claims_with_sources[:45]]
    ) or "No structured claims extracted."

    corroborated_text = "\n".join(
        [
            f"- CONFIRMED (entailment {x['entailment_score']}): \"{x['claim_a']}\" AND \"{x['claim_b']}\""
            for x in verification_summary.get("corroborated", [])[:12]
        ]
    ) or "None detected."

    contradictions_text = "\n".join(
        [
            (
                f"- CONFLICT (contradiction {x['contradiction_score']}):\n"
                f"  * Source A ({x['source_a']}): {x['claim_a']}\n"
                f"  * Source B ({x['source_b']}): {x['claim_b']}\n"
                f"  * Analysis: {x['explanation']}"
            )
            for x in verification_summary.get("contradictions", [])[:12]
        ]
    ) or "No major contradictions detected."

    prompt = f"""Write an authoritative, well-structured research report in Markdown answering the objective below.

Rules:
1. Cite evidence inline using numbered brackets like [1], [2] matching the Sources list.
2. Include these exact sections:
   - ## Executive Summary
   - ## Key Findings (Cross-Verified)
   - ## Contradictory Findings & Debates
   - ## Methodology & Source Credibility Overview
   - ## Conclusion & Recommendations
   - ## References
3. In References, list each numbered source as a clickable Markdown link.
4. Never invent citations or facts not supported by the extracted claims and sources.

Research Objective: {objective}

Extracted Claims (tagged with citation number):
{claims_text}

Cross-Verified (Corroborated) Pairs:
{corroborated_text}

Contradictory Findings:
{contradictions_text}

Sources:
{bibliography}
"""
    if feedback:
        prompt += f"\nHuman Reviewer Revision Instructions:\n{feedback}"

    response = invoke_llm(prompt, temperature=0.2)
    return extract_text_response(response.content)
