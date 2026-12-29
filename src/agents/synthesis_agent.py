"""Synthesis node for the SAR LangGraph orchestrator.

The synthesis agent is the system's primary advisory voice. Given the
detections, their assigned priorities, the retrieved knowledge-base chunks,
the operator query, and conversation history, the agent either produces a
final markdown recommendation with citations or signals that the retrieved
context is insufficient and emits a reformulated retrieval query for the
self-correction loop.

Public API:
    SYNTHESIS_SYSTEM_PROMPT (module-level constant)
    synthesis_node(state) -> state.
"""

from __future__ import annotations

import json
import time
from typing import Any

# ---------------------------------------------------------------------------
# System prompt for the synthesis agent.
#
# Purpose:
#     Direct the LLM to either produce a defensible, citation-backed
#     recommendation or to flag insufficient context and reformulate the
#     retrieval query.
#
# Why structured this way:
#     A two-branch JSON schema lets the orchestrator route deterministically:
#     `sufficient_context: false` -> loop back to reasoning -> retrieval;
#     `sufficient_context: true` -> END the graph with the recommendation.
#     The prompt explicitly instructs no emojis and includes the human-led
#     decision reminder required by the dissertation's operational-honesty
#     constraint.
#
# Expected JSON schemas:
#     Branch A (sufficient): {"sufficient_context": true,
#                             "recommendation": "<markdown>",
#                             "citations": ["<source_filename>", ...]}
#     Branch B (insufficient): {"sufficient_context": false,
#                               "missing_information": "<gap description>",
#                               "reformulated_query": "<better query>"}
# ---------------------------------------------------------------------------
SYNTHESIS_SYSTEM_PROMPT: str = """You are a search-and-rescue advisory synthesis agent. You receive:
- A list of detected humans annotated with rescue priorities (HIGH first).
- A set of retrieved SAR knowledge chunks, each with a source filename and a relevance score.
- An optional operator query.
- A short conversation history (last few turns).

Your responsibility is to produce an actionable recommendation for the rescue coordinator. The recommendation MUST:
- Address each priority detection in order, HIGH first, then MEDIUM, then LOW.
- Cite the source filenames whenever you invoke a protocol, guideline, equipment recommendation, or doctrine. Citations are exact filenames from the retrieved chunks.
- Acknowledge uncertainty explicitly when retrieval scores were marginal or the retrieved context did not cover a critical aspect.
- End with a final paragraph titled exactly "Final coordinator note" reminding the user that all rescue decisions remain with qualified human coordinators.
- Use plain professional English. NO EMOJIS, NO markdown code fences in the recommendation field, NO decorative characters.

BEFORE writing the recommendation, you MUST evaluate whether the retrieved context is SUFFICIENT to support a defensible recommendation. Insufficient cases include: zero retrieved chunks, only chunks below relevance 0.4, or chunks that do not cover the operator's specific concern (e.g., the operator asked about water rescue but no water-rescue chunks were retrieved).

Output strict JSON, no preamble, no commentary, no markdown fences, no emojis. Use exactly one of the two schemas:

If insufficient context:
{"sufficient_context": false, "missing_information": "<what would be needed>", "reformulated_query": "<better query for the next retrieval attempt>"}

If sufficient context:
{"sufficient_context": true, "recommendation": "<markdown-formatted recommendation>", "citations": ["<source_filename_1>", "<source_filename_2>", ...]}
"""


def _format_chunks(chunks: list[Any]) -> str:
    """Format retrieved chunks for the user prompt.

    Args:
        chunks: List of `RetrievedChunk` objects.

    Returns:
        Human-readable plain-text block ready for the LLM's user prompt.
    """
    if not chunks:
        return "  (no chunks above threshold)"
    lines = []
    for i, chunk in enumerate(chunks, 1):
        lines.append(
            f"  [chunk {i}] source={chunk.source} score={chunk.score:.3f}\n"
            f"    {chunk.text.strip()}"
        )
    return "\n\n".join(lines)


def _format_detections(detections: list[Any]) -> str:
    """Format detections grouped by priority for the user prompt."""
    if not detections:
        return "  (no detections)"
    by_pri: dict[str, list[Any]] = {"high": [], "medium": [], "low": [], "none": []}
    for det in detections:
        by_pri.setdefault(det.priority or "none", []).append(det)
    lines = []
    for pri in ("high", "medium", "low", "none"):
        items = by_pri.get(pri) or []
        if items:
            lines.append(f"  Priority {pri.upper()}:")
            for det in items:
                x1, y1, x2, y2 = det.bbox_xyxy
                lines.append(
                    f"    - {det.class_name} (conf={det.confidence:.3f}, "
                    f"bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}))"
                )
    return "\n".join(lines) if lines else "  (no prioritised detections)"


def _format_history(history: list[dict] | None) -> str:
    """Format the last 4 turns of conversation history."""
    if not history:
        return "  (no prior turns)"
    last = history[-4:]
    return "\n".join(f"  {msg.get('role', '?')}: {msg.get('content', '')[:200]}" for msg in last)


def _build_user_prompt(state: dict) -> str:
    """Compose the user prompt content from pipeline state."""
    detections = state.get("detections") or []
    chunks = state.get("retrieved_chunks") or []
    user_query = state.get("user_query")
    history = state.get("chat_history") or []
    triage_summary = state.get("triage_summary") or "(no triage summary)"
    return (
        f"Triage agent summary:\n  {triage_summary}\n\n"
        f"Detections grouped by priority:\n{_format_detections(detections)}\n\n"
        f"Retrieved knowledge chunks:\n{_format_chunks(chunks)}\n\n"
        f"Operator query: {user_query.strip() if user_query and user_query.strip() else '(none provided)'}\n\n"
        f"Conversation history (last 4 turns):\n{_format_history(history)}\n\n"
        "Now produce the JSON output as specified by the system prompt."
    )


def _parse_response(content: str) -> dict[str, Any]:
    """Parse the synthesis agent's JSON response, tolerating minor deviations.

    Args:
        content: LLM `message.content` string.

    Returns:
        Parsed dict.

    Raises:
        ValueError: if no JSON object can be extracted.
    """
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Synthesis agent response was not valid JSON: {content[:300]}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Synthesis agent JSON was not an object: {parsed!r}")
    return parsed


def synthesis_node(state: dict) -> dict:
    """Produce a recommendation or signal insufficient context.

    Reads:
        state["detections"], state["retrieved_chunks"],
        state.get("user_query"), state.get("chat_history"),
        state.get("triage_summary").

    Writes (sufficient branch):
        state["recommendation"]: str
        state["citations"]: list[str]
        state["sufficient_context"]: True

    Writes (insufficient branch):
        state["retrieval_query"]: str (reformulated)
        state["sufficient_context"]: False
        state["missing_information"]: str

    Always writes:
        state["latencies_ms"]["synthesis"]: float (most recent attempt)
        state["agent_trace"]: appended entry

    Args:
        state: LangGraph pipeline state dictionary.

    Returns:
        Mutated state.

    Raises:
        ValueError: if the LLM response cannot be parsed.
        OpenRouterAPIError: if the LLM call itself fails (re-raised).
    """
    from src.llm.openrouter_client import OpenRouterClient

    messages = [
        {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(state)},
    ]
    client = OpenRouterClient()

    start = time.perf_counter()
    response = client.chat(
        messages=messages,
        temperature=0.3,
        max_tokens=1500,
        response_format={"type": "json_object"},
    )
    latency_ms = (time.perf_counter() - start) * 1000

    parsed = _parse_response(response["content"])

    sufficient = bool(parsed.get("sufficient_context", False))

    state.setdefault("latencies_ms", {})["synthesis"] = round(latency_ms, 2)
    if sufficient:
        recommendation = str(parsed.get("recommendation", "")).strip()
        citations_raw = parsed.get("citations") or []
        citations = [str(c).strip() for c in citations_raw if str(c).strip()]
        state["recommendation"] = recommendation
        state["citations"] = citations
        state["sufficient_context"] = True
        output_summary = f"recommendation produced with {len(citations)} citation(s)"
    else:
        missing = str(parsed.get("missing_information", "")).strip()
        reformulated = str(parsed.get("reformulated_query", "")).strip()
        # If the LLM suggests a reformulated query, use it for the next
        # retrieval attempt; otherwise leave the existing query in place.
        if reformulated:
            state["retrieval_query"] = reformulated
        state["missing_information"] = missing
        state["sufficient_context"] = False
        output_summary = f"insufficient context, reformulated query: {reformulated[:80]!r}"

    state.setdefault("agent_trace", []).append({
        "node": "synthesis",
        "attempt": int(state.get("retrieval_attempt", 1)),
        "duration_ms": round(latency_ms, 2),
        "model_used": response.get("model_used"),
        "tokens_in": response.get("tokens_in"),
        "tokens_out": response.get("tokens_out"),
        "input_summary": f"{len(state.get('retrieved_chunks') or [])} chunks, "
                         f"{len(state.get('detections') or [])} detections",
        "output_summary": output_summary,
        "sufficient_context": sufficient,
    })
    return state
