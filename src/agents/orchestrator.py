"""LangGraph state-machine orchestrator for the SAR agentic pipeline.

This module compiles a four-node LangGraph state machine with a
self-correction loop: detection -> reasoning -> retrieval -> synthesis,
where the synthesis node can route back to reasoning when retrieved
context is insufficient. The graph is compiled once and cached at module
level so each call to `run_pipeline` reuses the compiled artefact.

Public API:
    PipelineResult dataclass
    MAX_RETRIEVAL_ATTEMPTS constant
    build_graph() -> CompiledGraph
    run_pipeline(image, query, history, settings) -> PipelineResult

Side effects:
    None on disk.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

# The maximum number of retrieval attempts before the synthesis agent's
# loop-back is short-circuited. Two attempts is a safety cap that prevents
# infinite loops while still giving the system a chance to recover from a
# poor initial query.
MAX_RETRIEVAL_ATTEMPTS: int = 2


@dataclass
class PipelineResult:
    """Final, public result of a pipeline run.

    All fields are populated even when the pipeline short-circuits (for
    example, on the no-detection path). Empty lists or strings are used
    for absent values so the consumer never has to handle Optional.
    """

    detections: list = field(default_factory=list)
    annotated_image: Any = None
    retrieved_chunks: list = field(default_factory=list)
    recommendation: str = ""
    citations: list[str] = field(default_factory=list)
    latencies_ms: dict[str, float] = field(default_factory=dict)
    triage_summary: str = ""
    agent_trace: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    sufficient_context: bool = False
    retrieval_attempts: int = 0


# Module-level compiled-graph cache.
_GRAPH_CACHE: dict[str, Any] = {}


def _route_after_detection(state: dict) -> str:
    """Conditional edge: short-circuit when no detections.

    Args:
        state: LangGraph pipeline state.

    Returns:
        "reasoning" if at least one detection, "no_detection" otherwise.
    """
    return "reasoning" if (state.get("detections") or []) else "no_detection"


def _route_after_synthesis(state: dict) -> str:
    """Conditional edge: loop back if context insufficient and budget remains.

    Args:
        state: LangGraph pipeline state.

    Returns:
        "reasoning" if `sufficient_context` is False AND the retrieval
        budget has not been exhausted; "end" otherwise.
    """
    sufficient = bool(state.get("sufficient_context", False))
    attempts = int(state.get("retrieval_attempt", 0))
    if not sufficient and attempts < MAX_RETRIEVAL_ATTEMPTS:
        return "reasoning"
    return "end"


def _no_detection_terminal(state: dict) -> dict:
    """Terminal node used when the detector returns zero detections.

    Populates the state with a friendly empty-result recommendation
    instead of invoking the LLM stack.

    Args:
        state: LangGraph pipeline state.

    Returns:
        Mutated state.
    """
    state["recommendation"] = (
        "No human postures were detected in the supplied image. "
        "Recommended actions: (a) re-image the area at a different altitude or angle, "
        "(b) consider switching from electro-optical to thermal sensor if conditions favour it, "
        "(c) review surrounding terrain segments before declaring the segment clear. "
        "\n\nFinal coordinator note: this system provides AI-generated assistance only; "
        "all rescue decisions remain with qualified human coordinators."
    )
    state["citations"] = []
    state["sufficient_context"] = True
    state["retrieved_chunks"] = []
    state["triage_summary"] = "No detections produced; reasoning, retrieval, and synthesis nodes were skipped."
    state.setdefault("agent_trace", []).append({
        "node": "no_detection_terminal",
        "duration_ms": 0.0,
        "input_summary": "0 detections",
        "output_summary": "empty-result recommendation",
    })
    return state


def build_graph() -> Any:
    """Compile and cache the LangGraph state machine.

    Returns:
        A compiled LangGraph object exposing `.invoke(state)`.
    """
    if "graph" in _GRAPH_CACHE:
        return _GRAPH_CACHE["graph"]

    # Local import keeps LangGraph out of import-time path for environments
    # that introspect this module without LangGraph installed.
    from langgraph.graph import StateGraph, END

    from src.agents.detection_agent import detection_node
    from src.agents.reasoning_agent import reasoning_node
    from src.agents.retrieval_agent import retrieval_node
    from src.agents.synthesis_agent import synthesis_node

    # Use a permissive `dict` schema; PipelineState is a TypedDict in spec
    # but LangGraph accepts plain dicts which keeps the agent modules
    # decoupled from a shared state class.
    graph = StateGraph(dict)

    graph.add_node("detection", detection_node)
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("synthesis", synthesis_node)
    graph.add_node("no_detection_terminal", _no_detection_terminal)

    graph.set_entry_point("detection")

    # Conditional after detection: branch into reasoning OR terminal.
    graph.add_conditional_edges(
        "detection",
        _route_after_detection,
        {
            "reasoning": "reasoning",
            "no_detection": "no_detection_terminal",
        },
    )

    # Linear sequence reasoning -> retrieval -> synthesis.
    graph.add_edge("reasoning", "retrieval")
    graph.add_edge("retrieval", "synthesis")

    # Conditional after synthesis: loop back to reasoning OR terminate.
    graph.add_conditional_edges(
        "synthesis",
        _route_after_synthesis,
        {
            "reasoning": "reasoning",
            "end": END,
        },
    )

    # Terminal short-circuit for no-detection case.
    graph.add_edge("no_detection_terminal", END)

    compiled = graph.compile()
    _GRAPH_CACHE["graph"] = compiled
    return compiled


def run_pipeline(
    image: Any,
    query: str | None = None,
    history: list[dict] | None = None,
    settings: dict | None = None,
) -> PipelineResult:
    """Execute the SAR agentic pipeline against a single drone image.

    Args:
        image: PIL.Image-compatible input. Pillow is loaded lazily.
        query: Optional operator-supplied free-text question.
        history: Last few turns of conversation history (each turn a dict
            with `role` and `content`).
        settings: Optional dict of overrides:
            - `yolo_weights`: path to YOLO weights file
            - `yolo_conf`: confidence threshold
            - `yolo_iou`: NMS IoU threshold
            - `top_k`: top-k for retrieval
            - `score_threshold`: relevance threshold for retrieval
            - `index_dir`: path to FAISS index dir

    Returns:
        PipelineResult with all output fields populated.
    """
    state: dict[str, Any] = {
        "image": image,
        "user_query": query or "",
        "chat_history": history or [],
        "settings": settings or {},
        "detections": [],
        "annotated_image": None,
        "triage_summary": "",
        "priority_assignments": {},
        "retrieval_query": "",
        "retrieved_chunks": [],
        "retrieval_attempt": 0,
        "sufficient_context": False,
        "recommendation": "",
        "citations": [],
        "latencies_ms": {},
        "agent_trace": [],
        "errors": [],
    }

    graph = build_graph()
    start = time.perf_counter()
    try:
        # `invoke` runs the compiled graph synchronously to completion.
        out_state = graph.invoke(state)
    except Exception as exc:
        # Capture the failure into the trace and return a partial result so
        # the Streamlit layer can render what we got rather than crash.
        state.setdefault("errors", []).append({
            "phase": "graph_invoke",
            "error_type": type(exc).__name__,
            "message": str(exc),
        })
        out_state = state
    total_ms = (time.perf_counter() - start) * 1000
    out_state.setdefault("latencies_ms", {})["total"] = round(total_ms, 2)

    return PipelineResult(
        detections=out_state.get("detections") or [],
        annotated_image=out_state.get("annotated_image"),
        retrieved_chunks=out_state.get("retrieved_chunks") or [],
        recommendation=out_state.get("recommendation") or "",
        citations=out_state.get("citations") or [],
        latencies_ms=out_state.get("latencies_ms") or {},
        triage_summary=out_state.get("triage_summary") or "",
        agent_trace=out_state.get("agent_trace") or [],
        errors=out_state.get("errors") or [],
        sufficient_context=bool(out_state.get("sufficient_context", False)),
        retrieval_attempts=int(out_state.get("retrieval_attempt", 0)),
    )
