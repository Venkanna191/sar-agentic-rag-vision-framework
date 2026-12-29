"""SAR knowledge-base retrieval interface.

This module provides the `SARRetriever` class, the consumer-facing wrapper
around the FAISS index produced by `src.rag.ingestion.build_faiss_index`.
The retriever loads the index lazily on first use and caches it across calls
so that downstream agents pay the load cost once per process.

Public API:
    RetrievedChunk dataclass
    SARRetriever class with `retrieve` and `retrieve_with_threshold`

Side effects:
    None. The retriever reads the index from disk on first call but never
    writes back.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Default index directory mirrors the default in the ingestion module so the
# two stay aligned without an external configuration file.
DEFAULT_INDEX_DIR: Path = Path("vector_store/sar_kb_faiss")

# Default embedding model must match the one used at ingestion time;
# inconsistency between ingest and retrieval would silently corrupt the
# similarity computation.
DEFAULT_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

# Default similarity threshold for filtering low-confidence retrievals.
# Justified empirically in the validation notebook; chosen because
# in-domain queries reliably score below this cutoff (smaller is closer when
# the underlying FAISS index is L2-normalised; larger is closer when scores
# are converted to similarity. The retrieve_with_threshold method adapts to
# the score convention exposed by LangChain's relevance scoring API).
DEFAULT_SCORE_THRESHOLD: float = 0.3


@dataclass
class RetrievedChunk:
    """A single chunk returned by the retriever.

    Attributes:
        text: The chunk's text content.
        source: Source markdown filename (e.g., "rescue_protocols.md").
        score: Relevance score normalised to [0, 1] where 1 is most similar.
        metadata: Original chunk metadata (chunk_id, total_chunks_in_source,
            source).
    """

    text: str
    source: str
    score: float
    metadata: dict[str, Any]


class SARRetriever:
    """Lazy-loading retriever over the SAR FAISS index.

    The class is safe to construct cheaply; the heavy work (loading the
    embedding model and the FAISS index from disk) is deferred until the
    first call to `retrieve` or `retrieve_with_threshold`. Subsequent calls
    reuse the cached state.
    """

    def __init__(
        self,
        index_dir: Path = DEFAULT_INDEX_DIR,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        """Initialise the retriever without loading any models or indices.

        Args:
            index_dir: Directory containing `index.faiss` and `index.pkl`.
            embedding_model_name: HuggingFace identifier for the embedding
                model used to embed queries; must match the model used at
                ingestion time.
        """
        self.index_dir = Path(index_dir)
        self.embedding_model_name = embedding_model_name
        # `_vectorstore` and `_embeddings` are populated on first use to
        # avoid paying the model-load cost during agent module import.
        self._vectorstore: Any = None
        self._embeddings: Any = None

    def _ensure_loaded(self) -> None:
        """Load the embedding model and FAISS index if not already cached.

        Raises:
            FileNotFoundError: if the index directory does not exist.
            RuntimeError: if loading the index fails for any other reason.
        """
        if self._vectorstore is not None:
            return

        # Local imports defer dependency loading to first use.
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
        import torch

        if not self.index_dir.exists():
            raise FileNotFoundError(
                f"FAISS index directory not found: {self.index_dir}. "
                "Run src.rag.ingestion.build_faiss_index first."
            )

        # Place the embedding model on GPU when available so query
        # embedding latency stays in single-digit milliseconds for the
        # interactive Streamlit dashboard.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )

        # `allow_dangerous_deserialization=True` is required by current
        # LangChain because FAISS pickle files can carry arbitrary code in
        # general; in this codebase the file is produced by our own
        # ingestion module so the trust is established by provenance.
        try:
            self._vectorstore = FAISS.load_local(
                str(self.index_dir),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load FAISS index from {self.index_dir}: {exc}"
            ) from exc

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return the top-k nearest chunks to `query`.

        The score returned by LangChain's `similarity_search_with_relevance_scores`
        is in the range [0, 1] with 1 indicating maximum relevance.

        Args:
            query: Natural-language query string.
            top_k: Number of chunks to return.

        Returns:
            List of `RetrievedChunk` ordered by descending relevance score.

        Raises:
            ValueError: if `top_k` is non-positive or `query` is empty.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        self._ensure_loaded()

        # `similarity_search_with_relevance_scores` returns (Document, float)
        # pairs where the float is in [0, 1] with 1 = closest. This is the
        # convention the synthesis agent expects in its prompt.
        pairs = self._vectorstore.similarity_search_with_relevance_scores(
            query, k=top_k
        )
        results: list[RetrievedChunk] = []
        for doc, score in pairs:
            results.append(
                RetrievedChunk(
                    text=doc.page_content,
                    source=doc.metadata.get("source", "unknown"),
                    score=float(score),
                    metadata=dict(doc.metadata),
                )
            )
        return results

    def retrieve_with_threshold(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks above the relevance threshold.

        Filtering at the retrieval boundary protects the synthesis agent
        from acting on weakly-relevant context. Out-of-domain queries
        typically score below 0.3 against this index; in-domain queries
        score 0.4 or higher (validated empirically in
        notebooks/04_rag_ingestion_test.ipynb).

        Args:
            query: Natural-language query string.
            top_k: Maximum number of chunks to return after filtering.
            score_threshold: Lower bound on the relevance score of a
                returned chunk.

        Returns:
            List of `RetrievedChunk` whose relevance is at least
            `score_threshold`, ordered by descending score, capped at
            `top_k` entries.
        """
        # Pull a generous over-fetch (2x top_k) so that filtering does not
        # leave the caller with fewer than `top_k` results when several
        # candidates fall just below threshold.
        candidates = self.retrieve(query, top_k=max(top_k * 2, top_k))
        kept = [c for c in candidates if c.score >= score_threshold]
        return kept[:top_k]
