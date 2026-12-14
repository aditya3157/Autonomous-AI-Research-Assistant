import os
from pathlib import Path
from dotenv import dotenv_values, load_dotenv

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)


def _is_configured(val: str, placeholder_prefixes: tuple[str, ...]) -> bool:
    cleaned = val.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered.startswith(("http://", "https://")) or ".com" in lowered or ".org" in lowered or "/" in lowered:
        return False
    return not any(lowered.startswith(p) for p in placeholder_prefixes)


def _read_env(key: str, default: str = "") -> str:
    """Read latest value from .env first, falling back to OS environment variables."""
    if ENV_PATH.exists():
        values = dotenv_values(ENV_PATH)
        val = values.get(key)
        if val is not None:
            return val.strip()
    return os.getenv(key, default).strip()


class Settings:
    """Centralized application settings loaded dynamically from .env and environment."""

    @property
    def GOOGLE_API_KEY(self) -> str:
        return _read_env("GOOGLE_API_KEY")

    @property
    def GEMINI_MODEL(self) -> str:
        return _read_env("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite"

    @property
    def TAVILY_API_KEY(self) -> str:
        return _read_env("TAVILY_API_KEY")

    @property
    def HF_TOKEN(self) -> str:
        return _read_env("HF_TOKEN")

    @property
    def SEMANTIC_SCHOLAR_API_KEY(self) -> str:
        return _read_env("SEMANTIC_SCHOLAR_API_KEY")

    @property
    def DATABASE_URL(self) -> str:
        return _read_env(
            "DATABASE_URL",
            "postgresql://research_user:research_pass@localhost:5433/research_db",
        )

    @classmethod
    def api_status(cls) -> dict[str, bool]:
        """Return configuration readiness flags for each external API."""
        inst = cls()
        return {
            "google_gemini": _is_configured(inst.GOOGLE_API_KEY, ("your_gemini",)),
            "tavily": _is_configured(inst.TAVILY_API_KEY, ("tvly-your_", "your_tavily")),
            "hugging_face": _is_configured(inst.HF_TOKEN, ("your_hf",)),
            "semantic_scholar": _is_configured(inst.SEMANTIC_SCHOLAR_API_KEY, ("your_semantic",)),
        }


settings = Settings()
