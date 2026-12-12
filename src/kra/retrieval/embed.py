"""Local embedding model wrapper (sentence-transformers). Cached per model name."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

# Query/document instruction prefixes used by BGE-family models for asymmetric search.
PREFIXES = {
    "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "sentence-transformers/all-MiniLM-L6-v2": ("", ""),
}


@lru_cache(maxsize=4)
def get_model(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)


def embed(name: str, texts: list[str], is_query: bool = False) -> list[list[float]]:
    q_prefix, d_prefix = PREFIXES.get(name, ("", ""))
    prefix = q_prefix if is_query else d_prefix
    vectors = get_model(name).encode(
        [prefix + t for t in texts], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()
