import os
from sentence_transformers import SentenceTransformer
from app.config import settings

_embed_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load the 384-d SentenceTransformer embedding model once."""
    global _embed_model
    if _embed_model is None:
        if settings.api_status()["hugging_face"]:
            os.environ.setdefault("HF_TOKEN", settings.HF_TOKEN)
        _embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _embed_model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Compute L2-normalized 384-dimensional embeddings for a list of strings."""
    if not texts:
        return []
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    return [vec.tolist() for vec in vectors]
