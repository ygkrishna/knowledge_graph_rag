"""Local sentence-transformer embeddings (no external API)."""
from functools import lru_cache

import config


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def embed_docs(texts: list) -> list:
    if not texts:
        return []
    return _model().encode(texts, batch_size=32, normalize_embeddings=True,
                           show_progress_bar=len(texts) > 200).tolist()


def embed_query(text: str) -> list:
    return _model().encode(config.QUERY_PREFIX + text, normalize_embeddings=True).tolist()
