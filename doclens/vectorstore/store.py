"""
ChromaDB vector store wrapper.

Provides a clean API for storing text chunks and searching by similarity.
ChromaDB persists to disk so embeddings survive restarts.

Interview notes:
- ChromaDB stores embeddings + metadata + documents in a single collection.
- We store metadata (page_number, source_file, source_type, chunk_index)
  alongside each vector so search results carry full provenance for citations.
- ``search()`` returns the top-k most similar chunks with their metadata.
- The store is initialised lazily on first use.
"""

import logging
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings as ChromaSettings

from doclens.config import get_settings
from doclens.ingestion.chunker import TextChunk
from doclens.vectorstore.embeddings import SentenceTransformerEmbeddingFunction

logger = logging.getLogger(__name__)

COLLECTION_NAME = "document_chunks"


@dataclass
class SearchResult:
    """A single vector search hit."""

    text: str
    score: float            # Similarity score (lower distance = more similar)
    page_number: int
    source_file: str
    source_type: str
    chunk_index: int


class VectorStore:
    """
    Wrapper around ChromaDB for document chunk storage and retrieval.

    Usage:
        store = VectorStore()
        store.add_chunks(chunks)                        # index
        results = store.search("revenue in Q4", k=5)    # query
    """

    def __init__(self, persist_dir: str | None = None, model_name: str | None = None):
        settings = get_settings()
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.model_name = model_name or settings.embedding_model

        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._embedding_fn = SentenceTransformerEmbeddingFunction(self.model_name)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore ready: %s (%d existing chunks)",
            self.persist_dir,
            self._collection.count(),
        )

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """
        Add text chunks to the vector store.

        Args:
            chunks: List of TextChunk objects from the ingestion pipeline.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        ids = [
            f"{c.source_file}::p{c.page_number}::c{c.chunk_index}" for c in chunks
        ]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "page_number": c.page_number,
                "source_file": c.source_file,
                "source_type": c.source_type,
                "chunk_index": c.chunk_index,
                "start_char": c.start_char,
                "end_char": c.end_char,
            }
            for c in chunks
        ]

        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info("Added %d chunks to vector store", len(chunks))
        return len(chunks)

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """
        Search for chunks most similar to the query.

        Args:
            query: Natural language search query.
            k: Number of results to return.

        Returns:
            List of SearchResult objects ordered by relevance.
        """
        results = self._collection.query(query_texts=[query], n_results=k)

        search_results: list[SearchResult] = []
        if results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            metadatas = results["metadatas"][0] if results["metadatas"] else [{}] * len(docs)
            distances = results["distances"][0] if results["distances"] else [0.0] * len(docs)

            for doc, meta, dist in zip(docs, metadatas, distances):
                search_results.append(
                    SearchResult(
                        text=doc,
                        score=1.0 - dist,  # Convert distance to similarity
                        page_number=meta.get("page_number", 0),
                        source_file=meta.get("source_file", ""),
                        source_type=meta.get("source_type", ""),
                        chunk_index=meta.get("chunk_index", 0),
                    )
                )

        return search_results

    def count(self) -> int:
        """Return the number of chunks in the store."""
        return self._collection.count()

    def clear(self) -> None:
        """Delete all chunks (useful for testing)."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Vector store cleared")
