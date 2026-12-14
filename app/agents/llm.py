from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
]


def get_llm(temperature: float = 0.2, model_name: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini LLM client with bounded timeout and retries."""
    if not settings.api_status()["google_gemini"]:
        raise ValueError(
            "GOOGLE_API_KEY is not configured in .env. Get a free key at https://aistudio.google.com/app/apikey"
        )
    return ChatGoogleGenerativeAI(
        model=model_name or settings.GEMINI_MODEL,
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=temperature,
        max_retries=3,
        timeout=120.0,
    )


def invoke_llm(prompt: str, schema=None, temperature: float = 0.2):
    """Invoke Gemini with automatic model fallback if primary model is unavailable or times out."""
    candidates = [settings.GEMINI_MODEL] + [m for m in FALLBACK_MODELS if m != settings.GEMINI_MODEL]
    last_exc: Exception | None = None

    for model_name in candidates:
        try:
            llm = get_llm(temperature=temperature, model_name=model_name)
            runnable = llm.with_structured_output(schema) if schema is not None else llm
            return runnable.invoke(prompt)
        except Exception as exc:
            last_exc = exc
            continue

    raise RuntimeError(f"All Gemini models failed. Last error: {last_exc}") from last_exc


def extract_text_response(content) -> str:
    """Normalize string or multipart list content returned by LangChain models."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)
