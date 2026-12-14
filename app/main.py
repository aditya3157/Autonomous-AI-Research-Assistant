import uuid
from contextlib import asynccontextmanager
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field
from langgraph.types import Command

from app.config import settings
from app.db import (
    check_db_health,
    create_job,
    delete_job,
    get_job_details,
    init_db,
    list_jobs,
    update_job_status,
)
from app.graph.workflow import build_research_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize PostgreSQL tables, pgvector extension, and LangGraph checkpointer."""
    init_db()
    graph, pool = build_research_graph()
    app.state.graph = graph
    app.state.pool = pool
    yield
    pool.close()


app = FastAPI(title="Autonomous AI Research Assistant", lifespan=lifespan)


class StartRequest(BaseModel):
    objective: str = Field(min_length=5, description="Research objective from the user")


class ApprovalRequest(BaseModel):
    action: str = Field(description="approve, replan, or revise")
    feedback: str = ""
    subtasks: list[dict] | None = None


def _run_graph_start(graph, job_id: str, objective: str) -> None:
    config = {"configurable": {"thread_id": job_id}}
    try:
        graph.invoke(
            {
                "job_id": job_id,
                "objective": objective,
                "plan_feedback": "",
                "report_feedback": "",
            },
            config=config,
        )
    except Exception as exc:
        update_job_status(job_id, "failed", error_message=str(exc))


def _run_graph_resume(graph, job_id: str, payload: dict) -> None:
    config = {"configurable": {"thread_id": job_id}}
    try:
        graph.invoke(Command(resume=payload), config=config)
    except Exception as exc:
        update_job_status(job_id, "failed", error_message=str(exc))


@app.get("/health")
def health_check():
    """Return PostgreSQL, pgvector, and API key configuration status."""
    try:
        db_info = check_db_health()
    except Exception as exc:
        db_info = {"connected": False, "pgvector_enabled": False, "error": str(exc)}
    return {
        "status": "ok" if db_info.get("connected") else "degraded",
        "database": db_info,
        "apis": settings.api_status(),
        "gemini_model": settings.GEMINI_MODEL,
    }


@app.get("/research")
def get_recent_jobs():
    """List recent research jobs stored in PostgreSQL."""
    return {"jobs": list_jobs()}


@app.post("/research/start")
def start_research(req: StartRequest, background_tasks: BackgroundTasks):
    """Create a research job and start subtask planning in the background."""
    api_flags = settings.api_status()
    if not api_flags["google_gemini"] or not api_flags["tavily"]:
        raise HTTPException(
            status_code=400,
            detail="Both GOOGLE_API_KEY and TAVILY_API_KEY must be configured in .env.",
        )

    job_id = str(uuid.uuid4())[:8]
    objective = req.objective.strip()
    create_job(job_id, objective)
    background_tasks.add_task(_run_graph_start, app.state.graph, job_id, objective)
    return {"job_id": job_id, "status": "planning"}


@app.get("/research/{job_id}")
def get_research(job_id: str):
    """Fetch complete research job state, subtasks, sources, claims, and verifications."""
    details = get_job_details(job_id)
    if not details:
        raise HTTPException(status_code=404, detail="Job not found")
    return details


@app.delete("/research/{job_id}")
def delete_research(job_id: str):
    """Delete a finished research job, its evidence, and its saved graph state."""
    details = get_job_details(job_id)
    if not details:
        raise HTTPException(status_code=404, detail="Job not found")

    if details["job"]["status"] in {
        "planning", "researching", "extracting_and_embedding",
        "verifying", "synthesizing", "completing",
    }:
        raise HTTPException(status_code=409, detail="Wait for this research job to finish before deleting it.")

    checkpointer = getattr(app.state.graph, "checkpointer", None)
    try:
        if checkpointer is not None:
            checkpointer.delete_thread(job_id)
        if not delete_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete research job: {exc}") from exc

    return {"deleted": True, "job_id": job_id}


@app.post("/research/{job_id}/approve")
def approve_or_feedback(job_id: str, req: ApprovalRequest, background_tasks: BackgroundTasks):
    """Resume a paused LangGraph research thread in the background."""
    details = get_job_details(job_id)
    if not details:
        raise HTTPException(status_code=404, detail="Job not found")

    current_status = details["job"]["status"]
    if req.action == "replan":
        next_status = "planning"
    elif current_status == "awaiting_plan_approval":
        next_status = "researching"
    elif req.action == "revise":
        next_status = "synthesizing"
    else:
        next_status = "completing"

    update_job_status(job_id, next_status)

    payload: dict = {"action": req.action, "feedback": req.feedback}
    if req.subtasks is not None:
        payload["subtasks"] = req.subtasks

    background_tasks.add_task(_run_graph_resume, app.state.graph, job_id, payload)
    return {"job_id": job_id, "status": next_status}
