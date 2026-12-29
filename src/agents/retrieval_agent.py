"""Retrieval node for the SAR LangGraph orchestrator.

This agent runs the `retrieval_query` produced by the reasoning node
through the FAISS-backed `SARRetriever`, applies the 0.3 score threshold,
and stores the results in state. Re-entries during the self-correction
loop simply re-run with the (possibly reformulated) query.

Public API:
    retrieval_node(state) -> state.

Side effects:
    None.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

# Module-level cache of the SARRetriever so multiple agent calls within the
# same process do not pay the embedding-model load cost twice.
_RETRIEVER_CACHE: dict[str, Any] = {}


def _get_retriever(index_dir: Path) -> Any:
    """Return a cached SARRetriever for `index_dir`, instantiating if needed.

    Args:
        index_dir: Path to the FAISS index directory.

    Returns:
        SARRetriever instance.
    """
    key = str(Path(index_dir).resolve())
    if key not in _RETRIEVER_CACHE:
        # Local import defers loading the LangChain stack until first use.
        from src.rag.retriever import SARRetriever
        _RETRIEVER_CACHE[key] = SARRetriever(index_dir=Path(index_dir))
    return _RETRIEVER_CACHE[key]


def retrieval_node(state: dict) -> dict:
    """Retrieve top-k chunks for the current `retrieval_query` in state.

    Reads:
        state["retrieval_query"]: str
        state.get("settings"): dict with `top_k`, `score_threshold`, `index_dir`

    Writes:
        state["retrieved_chunks"]: list[RetrievedChunk]
        state["retrieval_attempt"]: incremented counter
        state["latencies_ms"]["retrieval"]: float
        state["agent_trace"]: appended entry

    Args:
        state: LangGraph pipeline state dictionary.

    Returns:
        Mutated state.
    """
    settings = state.get("settings") or {}
    top_k = int(settings.get("top_k", 5))
    score_threshold = float(settings.get("score_threshold", 0.3))
    index_dir = Path(settings.get("index_dir", "vector_store/sar_kb_faiss"))
    query = (state.get("retrieval_query") or "").strip()

    retriever = _get_retriever(index_dir)

    start = time.perf_counter()
    if not query:
        # Defensive: if the reasoning agent failed to produce a query the
        # retrieval would degrade to nearest-to-empty noise; instead we
        # short-circuit with no chunks and record the issue in the trace.
        chunks = []
    else:
        chunks = retriever.retrieve_with_threshold(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
        )
    latency_ms = (time.perf_counter() - start) * 1000

    state["retrieved_chunks"] = chunks
    state["retrieval_attempt"] = int(state.get("retrieval_attempt", 0)) + 1
    state.setdefault("latencies_ms", {})[f"retrieval_{state['retrieval_attempt']}"] = round(latency_ms, 2)
    # Also keep the most-recent retrieval latency under the bare key so
    # downstream code can reference a single canonical value.
    state["latencies_ms"]["retrieval"] = round(latency_ms, 2)
    state.setdefault("agent_trace", []).append({
        "node": "retrieval",
        "attempt": state["retrieval_attempt"],
        "duration_ms": round(latency_ms, 2),
        "input_summary": f"query={query[:80]!r}, top_k={top_k}, threshold={score_threshold}",
        "output_summary": f"{len(chunks)} chunks above threshold",
    })
    return state
