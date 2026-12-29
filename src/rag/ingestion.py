"""SAR knowledge-base ingestion pipeline.

This module exposes the public function `build_faiss_index`, which loads the
six markdown documents under `knowledge_base/`, chunks them with a recursive
character splitter, embeds the chunks via `sentence-transformers/all-MiniLM-L6-v2`,
and persists the resulting FAISS index to `vector_store/sar_kb_faiss/`.
The module imports its dependencies lazily where reasonable so that downstream
notebooks can show import progress in stages.

Public API:
    build_faiss_index(knowledge_base_dir, output_dir, chunk_size, chunk_overlap,
                      embedding_model_name) -> dict[str, Any]

Side effects:
    Writes `index.faiss` and `index.pkl` into `output_dir`. No other disk writes.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

# Default chunk size: 500 characters captures a full paragraph of SAR doctrine
# without exceeding the 256-token soft limit of MiniLM-L6-v2.
DEFAULT_CHUNK_SIZE: int = 500

# Default overlap: 100 characters preserves continuity across paragraph
# boundaries so that retrieval queries spanning two paragraphs hit at least
# one chunk that contains both halves of the relevant context.
DEFAULT_CHUNK_OVERLAP: int = 100

# Default embedding model: all-MiniLM-L6-v2 is the standard 384-dimensional
# sentence-transformer with strong MTEB benchmarks, MIT-licensed, ~80 MB,
# and well-suited to short-form domain text such as SAR procedures.
DEFAULT_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

# Default knowledge-base location relative to repository root.
DEFAULT_KB_DIR: Path = Path("knowledge_base")

# Default index output directory.
DEFAULT_INDEX_DIR: Path = Path("vector_store/sar_kb_faiss")


def _load_markdown_documents(kb_dir: Path) -> list[Any]:
    """Load every markdown file in `kb_dir` as a LangChain Document.

    The custom loader path is preferred over `UnstructuredMarkdownLoader`
    because the SAR knowledge base is plain markdown without complex
    structure, and avoiding the heavy `unstructured` parser keeps cold-start
    latency low and reduces dependency footprint at runtime.

    Args:
        kb_dir: Directory containing the SAR knowledge-base markdown files.

    Returns:
        List of LangChain `Document` objects, each with metadata `source`
        set to the bare filename (without parent path).

    Raises:
        FileNotFoundError: if `kb_dir` does not exist or contains no
            markdown files.
    """
    # Local import: keeps module-level imports light and means the rest of
    # this module can be imported in environments that have not yet installed
    # langchain-core (for example, during static analysis).
    from langchain_core.documents import Document

    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge-base directory not found: {kb_dir}")

    # Discover markdown files in sorted order so that chunk_id values are
    # deterministic across runs even though the filesystem may not enumerate
    # in lexicographic order on all platforms.
    md_files = sorted(kb_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No markdown files found in {kb_dir}")

    documents: list[Any] = []
    for md_path in md_files:
        # Read with utf-8 explicitly to avoid locale-dependent decoding bugs.
        text = md_path.read_text(encoding="utf-8")
        # Strip a trailing newline run for consistent chunking behaviour.
        text = text.rstrip() + "\n"
        documents.append(
            Document(page_content=text, metadata={"source": md_path.name})
        )
    return documents


def _attach_chunk_metadata(chunks: list[Any]) -> list[Any]:
    """Annotate each chunk with chunk_id and total_chunks_in_source metadata.

    The retrieval agent uses these fields when displaying provenance and when
    reasoning about whether the retrieved chunks span enough of a source
    document to provide complete context.

    Args:
        chunks: Sequence of LangChain `Document` chunks produced by the
            text splitter; each must already have `metadata["source"]`.

    Returns:
        The same list of chunks, mutated in place to include
        `metadata["chunk_id"]` (sequential per source) and
        `metadata["total_chunks_in_source"]` (count of chunks for that source).
    """
    # First pass: count chunks per source so the per-source total can be
    # written into every chunk's metadata in the second pass.
    counts: dict[str, int] = {}
    for chunk in chunks:
        src = chunk.metadata.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1

    # Second pass: assign sequential chunk_id within each source.
    running: dict[str, int] = {}
    for chunk in chunks:
        src = chunk.metadata.get("source", "unknown")
        running[src] = running.get(src, 0) + 1
        chunk.metadata["chunk_id"] = running[src] - 1
        chunk.metadata["total_chunks_in_source"] = counts[src]
    return chunks


def _resolve_embedding_device() -> str:
    """Return "cuda" if a CUDA device is available, else "cpu".

    The retrieval pipeline runs the embedding model on GPU when present so
    that ingestion of the full knowledge base completes in seconds. The
    resolved device is logged in the metadata returned by `build_faiss_index`.

    Returns:
        "cuda" or "cpu".
    """
    # Local import: keeps torch out of import-time dependency graph for
    # any environment where torch is unavailable but unrelated parts of the
    # ingestion module are introspected.
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_faiss_index(
    knowledge_base_dir: Path = DEFAULT_KB_DIR,
    output_dir: Path = DEFAULT_INDEX_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Build and persist a FAISS vector index over the SAR knowledge base.

    This function is idempotent in effect (running it twice produces the same
    final index given the same inputs) but not in cost (it always re-embeds).
    Callers wanting to skip rebuilds when no inputs have changed should
    short-circuit at the call site.

    Args:
        knowledge_base_dir: Directory containing the six SAR markdown files.
            Defaults to `knowledge_base/` relative to the working directory.
        output_dir: Destination directory for the FAISS index. The directory
            is created if it does not exist.
        chunk_size: Maximum chunk length in characters used by the recursive
            character splitter.
        chunk_overlap: Overlap length in characters between adjacent chunks.
        embedding_model_name: HuggingFace model identifier for the
            sentence-transformer used to embed chunks.

    Returns:
        Metadata dictionary with the keys:
            total_docs, total_chunks, embedding_dim, chunk_size, chunk_overlap,
            embedding_model_name, embedding_device, build_time_seconds,
            output_path.

    Raises:
        FileNotFoundError: if the knowledge-base directory or its contents
            are missing.
        RuntimeError: if FAISS index construction fails.
    """
    # Local imports keep module top-level light and let static tooling parse
    # this file without LangChain installed.
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS

    knowledge_base_dir = Path(knowledge_base_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()

    # Load every markdown file as a single Document with the filename in
    # metadata so chunks remain traceable to their source after splitting.
    documents = _load_markdown_documents(knowledge_base_dir)

    # The RecursiveCharacterTextSplitter prefers paragraph and sentence
    # boundaries before falling back to whitespace and finally to character
    # cuts; this preserves natural reading units in the SAR doctrine.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(documents)
    chunks = _attach_chunk_metadata(chunks)

    # Resolve embedding device once and propagate to the embedding wrapper
    # via model_kwargs so the model is loaded directly to the GPU when
    # available, avoiding an extra host->device transfer at first use.
    device = _resolve_embedding_device()
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )

    # Probe the embedding dimension on a short test string so the metadata
    # returned to the caller includes the dimension without round-tripping
    # through the FAISS index API.
    embedding_dim = len(embeddings.embed_query("dimension probe"))

    # Build the FAISS index from the chunks. This call performs the bulk of
    # the embedding work; on GPU with 6 documents it completes in seconds.
    try:
        vectorstore = FAISS.from_documents(chunks, embeddings)
    except Exception as exc:
        raise RuntimeError(f"Failed to build FAISS index: {exc}") from exc

    # Persist to disk. LangChain writes `index.faiss` (binary index) and
    # `index.pkl` (chunk text and metadata) inside `output_dir`.
    vectorstore.save_local(str(output_dir))

    build_time = time.perf_counter() - start

    return {
        "total_docs": len(documents),
        "total_chunks": len(chunks),
        "embedding_dim": embedding_dim,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model_name": embedding_model_name,
        "embedding_device": device,
        "build_time_seconds": round(build_time, 3),
        "output_path": str(output_dir.resolve()),
    }


def count_words(text: str) -> int:
    """Return the whitespace-token count of `text`.

    A small helper used by the validation notebook's KB inventory cell.

    Args:
        text: Arbitrary string content.

    Returns:
        Number of whitespace-separated tokens.
    """
    # The regex collapses any whitespace run to a single split point; this
    # matches the rough intuition of "word count" used in the inventory
    # tabulation. It is not a linguistic word counter and does not need to be.
    return len(re.split(r"\s+", text.strip())) if text.strip() else 0
