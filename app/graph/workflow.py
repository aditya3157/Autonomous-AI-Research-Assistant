from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

from app.config import settings
from app.db import (
    clear_job_evidence,
    save_claim,
    save_source,
    save_subtasks,
    update_job_status,
)
from app.agents.planner import generate_plan
from app.agents.extractor import explain_contradiction, extract_claims_from_source
from app.agents.synthesizer import synthesize_report
from app.tools.web_search import search_tavily
from app.tools.academic_search import search_arxiv, search_semantic_scholar
from app.ml.embeddings import embed_texts
from app.ml.verifier import cross_verify_claims


class ResearchState(TypedDict):
    job_id: str
    objective: str
    plan_feedback: str
    subtasks: list[dict]
    sources: list[dict]
    stored_claims: list[dict]
    verification_summary: dict
    report_feedback: str
    report_markdown: str


def plan_node(state: ResearchState) -> dict:
    update_job_status(state["job_id"], "planning")
    subtasks = generate_plan(state["objective"], state.get("plan_feedback", ""))
    save_subtasks(state["job_id"], subtasks)
    return {"subtasks": subtasks}


def approve_plan_node(state: ResearchState) -> dict:
    update_job_status(state["job_id"], "awaiting_plan_approval")
    decision = interrupt(
        {
            "stage": "plan_approval",
            "subtasks": state["subtasks"],
        }
    )
    if decision.get("action") == "replan":
        return {"plan_feedback": decision.get("feedback", "Please refine the research subtasks.")}

    final_subtasks = decision.get("subtasks") or state["subtasks"]
    save_subtasks(state["job_id"], final_subtasks)
    return {"subtasks": final_subtasks, "plan_feedback": ""}


def route_after_plan_approval(state: ResearchState) -> str:
    if state.get("plan_feedback"):
        return "plan_node"
    return "research_and_extract_node"


def research_and_extract_node(state: ResearchState) -> dict:
    update_job_status(state["job_id"], "researching")
    clear_job_evidence(state["job_id"])

    all_sources: list[dict] = []
    seen_urls: set[str] = set()

    for st in state["subtasks"]:
        if not st.get("approved", True):
            continue
        query = st["search_query"]
        candidates = (
            search_tavily(query, max_results=2)
            + search_arxiv(query, max_results=1)
            + search_semantic_scholar(query, max_results=1)
        )
        for src in candidates:
            if src["url"] not in seen_urls:
                seen_urls.add(src["url"])
                src_id = save_source(state["job_id"], src)
                src["id"] = src_id
                all_sources.append(src)

    update_job_status(state["job_id"], "extracting_and_embedding")

    def _extract_one(src: dict) -> list[dict]:
        return extract_claims_from_source(state["objective"], src["title"], src["raw_content"])

    with ThreadPoolExecutor(max_workers=3) as executor:
        extracted_per_source = list(executor.map(_extract_one, all_sources))

    stored_claims: list[dict] = []
    for src, extracted in zip(all_sources, extracted_per_source):
        if not extracted:
            continue
        vectors = embed_texts([c["claim_text"] for c in extracted])
        for claim_item, vec in zip(extracted, vectors):
            claim_id = save_claim(
                state["job_id"],
                src["id"],
                claim_item["claim_text"],
                claim_item["topic_tag"],
                vec,
            )
            stored_claims.append(
                {
                    "id": claim_id,
                    "source_id": src["id"],
                    "source_url": src["url"],
                    "claim_text": claim_item["claim_text"],
                    "embedding": vec,
                }
            )

    return {"sources": all_sources, "stored_claims": stored_claims}


def verify_node(state: ResearchState) -> dict:
    update_job_status(state["job_id"], "verifying")
    summary = cross_verify_claims(
        job_id=state["job_id"],
        stored_claims=state.get("stored_claims", []),
        llm_explainer=explain_contradiction,
    )
    return {"verification_summary": summary}


def synthesize_node(state: ResearchState) -> dict:
    update_job_status(state["job_id"], "synthesizing")
    report = synthesize_report(
        objective=state["objective"],
        sources=state.get("sources", []),
        claims_with_sources=state.get("stored_claims", []),
        verification_summary=state.get("verification_summary", {}),
        feedback=state.get("report_feedback", ""),
    )
    update_job_status(state["job_id"], "awaiting_report_approval", report_markdown=report)
    return {"report_markdown": report}


def approve_report_node(state: ResearchState) -> dict:
    decision = interrupt(
        {
            "stage": "report_approval",
            "report_markdown": state["report_markdown"],
        }
    )
    if decision.get("action") == "revise":
        return {"report_feedback": decision.get("feedback", "Please improve clarity and citations.")}

    update_job_status(state["job_id"], "completed", report_markdown=state["report_markdown"])
    return {"report_feedback": ""}


def route_after_report_approval(state: ResearchState) -> str:
    if state.get("report_feedback"):
        return "synthesize_node"
    return END


def build_research_graph():
    """Compile the persistent LangGraph research state machine backed by PostgreSQL."""
    pool = ConnectionPool(
        conninfo=settings.DATABASE_URL,
        min_size=1,
        max_size=10,
        open=True,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()

    builder = StateGraph(ResearchState)
    builder.add_node("plan_node", plan_node)
    builder.add_node("approve_plan_node", approve_plan_node)
    builder.add_node("research_and_extract_node", research_and_extract_node)
    builder.add_node("verify_node", verify_node)
    builder.add_node("synthesize_node", synthesize_node)
    builder.add_node("approve_report_node", approve_report_node)

    builder.add_edge(START, "plan_node")
    builder.add_edge("plan_node", "approve_plan_node")
    builder.add_conditional_edges("approve_plan_node", route_after_plan_approval)
    builder.add_edge("research_and_extract_node", "verify_node")
    builder.add_edge("verify_node", "synthesize_node")
    builder.add_edge("synthesize_node", "approve_report_node")
    builder.add_conditional_edges("approve_report_node", route_after_report_approval)

    graph = builder.compile(checkpointer=checkpointer)
    return graph, pool
