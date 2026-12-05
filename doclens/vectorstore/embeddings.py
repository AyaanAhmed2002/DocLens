"""
Embedding utilities using sentence-transformers.

Wraps the sentence-transformers library to provide a simple
``embed_texts()`` function and a ChromaDB-compatible embedding function.

Interview notes:
- all-MiniLM-L6-v2 is a 22M-parameter model that runs on CPU in ~50ms
  per batch.  It maps text to 384-dimensional vectors.
- We download the model once and cache it (Hugging Face cache dir).
- The ChromaDB embedding function class lets Chroma call our model
  directly instead of using its default embedding.
"""

import logging
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

logger = logging.getLogger(__name__)

# Global model cache — loaded once, reused for all calls
_model = None


def _get_model(model_name: str = "all-MiniLM-L6-v2"):
    """Lazy-load the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", model_name)
        _model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded (dim=%d)", _model.get_sentence_embedding_dimension())
    return _model


def embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> list[list[float]]:
    """
    Embed a batch of texts into dense vectors.

    Args:
        texts: List of text strings to embed.
        model_name: Sentence-transformers model name.

    Returns:
        List of embedding vectors (each is a list of floats).
    """
    model = _get_model(model_name)
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()


class SentenceTransformerEmbeddingFunction(EmbeddingFunction):
    """
    ChromaDB-compatible embedding function backed by sentence-transformers.

    Pass an instance of this to ChromaDB's ``get_or_create_collection()``
    so Chroma uses our local model instead of its default.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name

    def __call__(self, input: Documents) -> Embeddings:
        return embed_texts(input, self.model_name)
