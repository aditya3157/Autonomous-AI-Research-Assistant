from fastapi.testclient import TestClient

from app.config import _is_configured
from app.db import (
    create_job,
    find_similar_claims_other_sources,
    get_conn,
    get_job_details,
    init_db,
    save_claim,
    save_source,
)
from app.tools.web_search import score_domain_credibility


def _cleanup_job(job_id: str) -> None:
    with get_conn(register_pgvector=False) as conn:
        conn.execute("DELETE FROM research_jobs WHERE id = %s", (job_id,))


def test_placeholder_detection():
    assert not _is_configured("", ("your_",))
    assert not _is_configured("your_gemini_api_key_here", ("your_gemini",))
    assert not _is_configured("tvly-your_tavily_key_here", ("tvly-your_",))
    assert not _is_configured("aistudio.google.com/app/apikey", ("your_gemini",))
    assert not _is_configured("https://app.tavily.com", ("tvly-your_",))
    assert _is_configured("tvly-realkey12345", ("tvly-your_",))


def test_domain_credibility_tiers():
    assert score_domain_credibility("https://www.nih.gov/research/paper") == 0.90
    assert score_domain_credibility("https://medium.com/some-blog") == 0.45
    assert score_domain_credibility("https://example.org/article") == 0.65


def test_health_endpoint_with_live_db():
    from app.main import app

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["database"]["connected"] is True
        assert body["database"]["pgvector_enabled"] is True


def test_pgvector_crud_and_similarity():
    init_db()
    job_id = "test_vec_01"
    _cleanup_job(job_id)
    try:
        create_job(job_id, "Test pgvector similarity")
        s1 = save_source(
            job_id,
            {
                "url": "https://source1.example.edu",
                "title": "Source One",
                "source_type": "web",
                "credibility_score": 0.9,
                "raw_content": "text one",
            },
        )
        s2 = save_source(
            job_id,
            {
                "url": "https://source2.example.org",
                "title": "Source Two",
                "source_type": "arxiv",
                "credibility_score": 0.88,
                "raw_content": "text two",
            },
        )

        vec_a = [1.0] + [0.0] * 383
        vec_b = [0.99] + [0.1] + [0.0] * 382
        save_claim(job_id, s1, "Solid-state batteries double energy density.", "battery", vec_a)
        save_claim(job_id, s2, "Solid-state cells face manufacturing yield hurdles.", "battery", vec_b)

        neighbors = find_similar_claims_other_sources(job_id, s1, vec_a, limit=3)
        assert len(neighbors) == 1
        assert neighbors[0]["source_id"] == s2
        assert neighbors[0]["similarity"] > 0.98
    finally:
        _cleanup_job(job_id)


def test_llm_fallback_switches_on_error(monkeypatch):
    import app.agents.llm as llm_mod

    called_models = []

    class FakeRunnable:
        def __init__(self, model_name):
            self.model_name = model_name

        def invoke(self, prompt):
            called_models.append(self.model_name)
            if self.model_name == llm_mod.settings.GEMINI_MODEL:
                raise RuntimeError("503 UNAVAILABLE")
            return f"ok from {self.model_name}"

    monkeypatch.setattr(llm_mod, "get_llm", lambda temperature=0.2, model_name=None: FakeRunnable(model_name))
    out = llm_mod.invoke_llm("hello")
    assert out.startswith("ok from ")
    assert len(called_models) == 2


def test_langgraph_hitl_checkpoints_with_postgres(monkeypatch):
    import app.graph.workflow as wf
    import app.main as main_mod
    from app.main import app

    monkeypatch.setattr(
        main_mod.settings,
        "api_status",
        lambda: {"google_gemini": True, "tavily": True, "hugging_face": False, "semantic_scholar": False},
    )

    monkeypatch.setattr(
        wf,
        "generate_plan",
        lambda objective, feedback="": [
            {"title": "Compare energy density", "search_query": "solid state vs lithium ion energy density", "approved": True}
        ],
    )
    monkeypatch.setattr(
        wf,
        "search_tavily",
        lambda q, max_results=2: [
            {
                "url": "https://web.example.edu/solid-state",
                "title": "Battery Review",
                "source_type": "web",
                "credibility_score": 0.9,
                "raw_content": "Solid-state batteries increase energy density by 40%.",
            }
        ],
    )
    monkeypatch.setattr(
        wf,
        "search_arxiv",
        lambda q, max_results=1: [
            {
                "url": "https://arxiv.org/abs/0000.00001",
                "title": "Battery Yield Study",
                "source_type": "arxiv",
                "credibility_score": 0.88,
                "raw_content": "Solid-state cells do not increase practical pack density due to pressure fixtures.",
            }
        ],
    )
    monkeypatch.setattr(wf, "search_semantic_scholar", lambda q, max_results=1: [])
    monkeypatch.setattr(
        wf,
        "extract_claims_from_source",
        lambda obj, title, content: [{"claim_text": content, "topic_tag": "batteries"}],
    )
    monkeypatch.setattr(
        wf,
        "explain_contradiction",
        lambda a, b: "Cell-level vs pack-level density assumptions differ.",
    )
    monkeypatch.setattr(
        wf,
        "embed_texts",
        lambda texts: [[1.0] + [0.0] * 383 for _ in texts],
    )
    monkeypatch.setattr(
        wf,
        "cross_verify_claims",
        lambda job_id, stored_claims, llm_explainer=None: {
            "corroborated": [],
            "contradictions": [
                {
                    "claim_a": stored_claims[0]["claim_text"],
                    "source_a": stored_claims[0]["source_url"],
                    "claim_b": stored_claims[1]["claim_text"],
                    "source_b": stored_claims[1]["source_url"],
                    "contradiction_score": 0.91,
                    "explanation": "Cell-level vs pack-level density assumptions differ.",
                }
            ],
        },
    )
    monkeypatch.setattr(
        wf,
        "synthesize_report",
        lambda objective, sources, claims_with_sources, verification_summary, feedback="": (
            f"## Executive Summary\nReport for {objective} [1][2].\n## References\n[1] Battery Review\n"
        ),
    )

    job_id = None
    try:
        with TestClient(app) as client:
            r_start = client.post("/research/start", json={"objective": "Evaluate solid-state EV batteries"})
            assert r_start.status_code == 200
            job_id = r_start.json()["job_id"]

            r_state1 = client.get(f"/research/{job_id}")
            assert r_state1.status_code == 200
            assert r_state1.json()["job"]["status"] == "awaiting_plan_approval"

            # Resume Checkpoint 1 (Plan Approval) -> runs search, extract, verify, synthesize -> pauses at Checkpoint 2
            r_approve1 = client.post(
                f"/research/{job_id}/approve",
                json={"action": "approve", "subtasks": r_state1.json()["subtasks"]},
            )
            assert r_approve1.status_code == 200

            r_state2 = client.get(f"/research/{job_id}")
            assert r_state2.json()["job"]["status"] == "awaiting_report_approval"
            assert len(r_state2.json()["sources"]) == 2

            # Resume Checkpoint 2 (Report Approval) -> completes job
            r_approve2 = client.post(
                f"/research/{job_id}/approve",
                json={"action": "approve"},
            )
            assert r_approve2.status_code == 200

            details = get_job_details(job_id)
            assert details["job"]["status"] == "completed"
            assert "Executive Summary" in details["job"]["report_markdown"]
    finally:
        if job_id:
            _cleanup_job(job_id)


def test_ml_embeddings_and_nli_contradiction_real():
    from app.ml.embeddings import embed_texts
    from app.ml.verifier import score_claim_pair

    vectors = embed_texts(["Solid-state batteries double EV range.", "Electric cars use batteries."])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384

    contra = score_claim_pair(
        "Solid-state batteries increase energy density by 50%.",
        "Solid-state batteries do not increase energy density.",
    )
    assert contra["verdict"] == "contradictory"
    assert contra["contradiction_score"] >= 0.55

    entail = score_claim_pair(
        "The researchers observed higher energy density in the battery.",
        "The study measured increased battery energy density.",
    )
    assert entail["verdict"] == "corroborated"
    assert entail["entailment_score"] >= 0.55
