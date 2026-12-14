from pydantic import BaseModel, Field
from app.agents.llm import invoke_llm


class SubtaskItem(BaseModel):
    title: str = Field(description="Clear, concise research sub-question")
    search_query: str = Field(description="Focused search keywords for web and academic APIs")


class ResearchPlan(BaseModel):
    subtasks: list[SubtaskItem] = Field(description="3 to 5 non-overlapping research subtasks")


def generate_plan(objective: str, feedback: str = "") -> list[dict]:
    """Break a user research objective into 3-5 structured subtasks with search queries."""
    prompt = f"""You are a lead research strategist.
Break the following research objective into 3 to 5 specific, distinct subtasks with focused search queries suitable for web search and academic paper databases.

Objective: {objective}
"""
    if feedback:
        prompt += f"\nIncorporate this human reviewer feedback into the revised plan:\n{feedback}"

    result: ResearchPlan = invoke_llm(prompt, schema=ResearchPlan, temperature=0.2)
    return [{"title": s.title, "search_query": s.search_query, "approved": True} for s in result.subtasks]
