"""Reasoning / triage node for the SAR LangGraph orchestrator.

This agent ingests the list of YOLO detections produced by the Detection
node and uses an LLM to produce three outputs: a per-detection rescue
priority, a 2-3 sentence triage rationale, and a reformulated retrieval
query that captures operational context for downstream RAG retrieval.

Public API:
    TRIAGE_SYSTEM_PROMPT (module-level constant)
    reasoning_node(state) -> state.

Side effects:
    None on disk. The agent issues exactly one LLM call per invocation.
"""

from __future__ import annotations

import json
import time
from typing import Any

# ---------------------------------------------------------------------------
# System prompt for the triage agent.
#
# Purpose:
#     Instructs the LLM to assign rescue priorities to each detection
#     using the lying-down/not-defined rules from the SAR posture-to-priority
#     mapping in knowledge_base/triage_guidelines.md, and to reformulate
#     the operator query into a retrieval query for the RAG layer.
#
# Why structured this way:
#     The LLM must emit strict JSON so the Python side can parse it without
#     fragile string scraping. We list explicit priority rules to anchor the
#     model's output against the project's posture taxonomy. We disallow
#     emojis explicitly because the entire system has a no-emoji policy.
#
# Expected JSON schema:
#     {"priority_assignments": {"<detection_index>": "<priority>"},
#      "triage_summary": "<rationale>",
#      "retrieval_query": "<query>"}
# ---------------------------------------------------------------------------
TRIAGE_SYSTEM_PROMPT: str = """You are a search-and-rescue triage reasoning agent. Given a list of human detections (class, confidence, bounding box) from a drone image and an optional operator query, you assign a rescue priority to each detection and produce a concise triage summary.

Priority rules:
- HIGH: lying_down, not_defined, or any detection where the operator query indicates injury, distress, or unconsciousness.
- MEDIUM: seated (potentially injured, exhausted, or resting), Running (could indicate distress or escape), or low-confidence detections requiring closer inspection.
- LOW: stands, Walking (likely ambulatory and self-sufficient).
- NONE: detections with confidence below 0.20 that are likely false positives.

You also produce a reformulated retrieval query that captures the operational context for downstream knowledge-base retrieval. The retrieval query should be specific enough to surface relevant SAR protocols, triage guidelines, equipment recommendations, or terrain considerations. Combine the most clinically informative detection with the operator query if one was supplied.

You MUST respond with strict JSON, no preamble, no commentary, no emojis, no markdown code fences. The JSON object MUST contain exactly these keys:
{
  "priority_assignments": {"<detection_index>": "<priority>"},
  "triage_summary": "<2-3 sentence rationale>",
  "retrieval_query": "<reformulated query for RAG>"
}

priority_assignments keys are the integer detection indices supplied to you, encoded as strings. Values are exactly one of "high", "medium", "low", "none" in lowercase.
"""


def _build_user_prompt(detections: list[Any], user_query: str | None) -> str:
    """Format the per-call user prompt enumerating every detection.

    Args:
        detections: Sequence of Detection objects from the Detection node.
        user_query: Optional operator-supplied free-text query.

    Returns:
        A plain-text prompt body the LLM consumes alongside the system prompt.
    """
    lines = []
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox_xyxy
        lines.append(
            f"  [{idx}] class={det.class_name} confidence={det.confidence:.3f} "
            f"bbox_xyxy=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
        )
    detections_block = "\n".join(lines) if lines else "  (no detections)"
    query_block = (
        f"Operator query: {user_query.strip()}"
        if user_query and user_query.strip()
        else "Operator query: (none provided)"
    )
    return (
        f"Detections from the drone image:\n{detections_block}\n\n"
        f"{query_block}\n\n"
        "Produce the JSON output exactly as specified by the system prompt."
    )


def _parse_response(content: str) -> dict[str, Any]:
    """Parse the JSON content returned by the LLM.

    The function is tolerant of common minor deviations from spec: leading
    or trailing whitespace, code fences, and surrounding quotes. Any other
    deviation causes a ValueError so the orchestrator's error path engages.

    Args:
        content: Raw string from the LLM's `message.content`.

    Returns:
        Parsed dictionary expected to contain priority_assignments,
        triage_summary, retrieval_query.

    Raises:
        ValueError: if no valid JSON object can be extracted from `content`.
    """
    text = content.strip()
    # Strip common code-fence wrappers some models still emit despite the
    # response_format hint, e.g. ```json ... ``` or ``` ... ```.
    if text.startswith("```"):
        # Drop the first fence line.
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        # Drop trailing closing fence.
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Reasoning agent response was not valid JSON: {content[:200]}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Reasoning agent JSON was not an object: {parsed!r}")
    return parsed


def reasoning_node(state: dict) -> dict:
    """Assign priorities, write a triage summary, and reformulate the retrieval query.

    Reads:
        state["detections"], state.get("user_query")

    Writes:
        state["priority_assignments"]: dict[int, str]
        state["triage_summary"]: str
        state["retrieval_query"]: str
        state["detections"][i].priority: str (per detection)
        state["latencies_ms"]["reasoning"]: float
        state["agent_trace"]: appended entry

    Args:
        state: LangGraph pipeline state dictionary.

    Returns:
        Mutated state.

    Raises:
        ValueError: if the LLM response cannot be parsed.
        OpenRouterAPIError: if the LLM call itself fails (re-raised).
    """
    # Local import keeps openrouter_client out of the import graph for
    # static analysis tools that introspect agent modules.
    from src.llm.openrouter_client import OpenRouterClient

    detections = state.get("detections") or []
    user_query = state.get("user_query")

    # Build messages for the chat-completions API.
    messages = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(detections, user_query)},
    ]

    client = OpenRouterClient()

    # Issue the LLM call. Errors propagate to the orchestrator, which logs
    # them in state["errors"] and decides whether to retry.
    start = time.perf_counter()
    response = client.chat(
        messages=messages,
        temperature=0.2,
        max_tokens=512,
        response_format={"type": "json_object"},
    )
    latency_ms = (time.perf_counter() - start) * 1000

    parsed = _parse_response(response["content"])

    # Defensive defaults for any missing keys.
    priority_assignments_raw = parsed.get("priority_assignments") or {}
    triage_summary = str(parsed.get("triage_summary", "")).strip()
    retrieval_query = str(parsed.get("retrieval_query", "")).strip()

    # Normalise priority values to lowercase and to the valid four-set.
    valid_priorities = {"high", "medium", "low", "none"}
    priority_assignments: dict[int, str] = {}
    for k, v in priority_assignments_raw.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        priority_value = str(v).strip().lower()
        if priority_value not in valid_priorities:
            priority_value = "none"
        priority_assignments[idx] = priority_value

    # Attach priority back onto each Detection object so downstream nodes
    # and renderers can colour boxes by priority without re-looking-up the
    # dict.
    for idx, det in enumerate(detections):
        det.priority = priority_assignments.get(idx, "none")

    # Fallback retrieval query if the LLM failed to produce one.
    if not retrieval_query:
        retrieval_query = user_query or "search and rescue priority assessment"

    # Update state.
    state["priority_assignments"] = priority_assignments
    state["triage_summary"] = triage_summary
    state["retrieval_query"] = retrieval_query
    state.setdefault("latencies_ms", {})["reasoning"] = round(latency_ms, 2)
    state.setdefault("agent_trace", []).append({
        "node": "reasoning",
        "duration_ms": round(latency_ms, 2),
        "model_used": response.get("model_used"),
        "tokens_in": response.get("tokens_in"),
        "tokens_out": response.get("tokens_out"),
        "input_summary": f"{len(detections)} detections, user_query={'set' if user_query else 'unset'}",
        "output_summary": f"retrieval_query={retrieval_query[:80]!r}, priorities={priority_assignments}",
    })
    return state
