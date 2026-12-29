"""SAR Coordinator Dashboard — Streamlit entry point.

This file is the single user-facing artefact of Phase 4 of the
dissertation. It is a thin presentation layer over the Phase 3 LangGraph
orchestrator: every detection, retrieval, and recommendation rendered in
the UI comes from `src.agents.orchestrator.run_pipeline`. No business logic
runs in this file beyond layout, session-state management, and
visualisation. The five-tab structure (Detect & Advise, Detection History,
Conversation, Pipeline Trace, About) corresponds one-to-one with the
project's master prompt.

Entry point:
    `streamlit run app/streamlit_app.py`

Dependencies:
    The orchestrator contract `src.agents.orchestrator.run_pipeline(image,
    query, history, settings) -> PipelineResult`. The Streamlit app neither
    imports nor calls the LLM client, FAISS index, or YOLO model directly.
"""

from __future__ import annotations

import io
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image
from dotenv import load_dotenv

# ==== Path bootstrap ====
# The Streamlit app may be launched from any directory; resolve project
# root deterministically so `import src...` succeeds regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load environment secrets early (OPENROUTER_API_KEY).
load_dotenv(PROJECT_ROOT / ".env")

# Local imports must follow the path bootstrap.
from src.agents.orchestrator import run_pipeline, PipelineResult  # noqa: E402
from src.utils.image_utils import load_image_from_bytes  # noqa: E402

# ==== Constants ====

# Resource paths the dashboard's status panel checks. These are advisory
# only; the orchestrator validates them again before each run.
YOLO_WEIGHTS = PROJECT_ROOT / "models" / "yolov11_sar_best.pt"
FAISS_INDEX_DIR = PROJECT_ROOT / "vector_store" / "sar_kb_faiss"

# Priority palette — used both for box colour and badge backgrounds.
PRIORITY_COLOURS = {
    "high": "#D7263D",
    "medium": "#F4A261",
    "low": "#2A9D8F",
    "none": "#6C757D",
    "": "#0066CC",
}

# Default sidebar values; mirror the constants in the agent modules so the
# user-facing defaults match the system-internal defaults.
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5
DEFAULT_TOPK = 5
DEFAULT_THRESHOLD = 0.3

# NFR threshold beyond which total latency is rendered as a warning chip.
LATENCY_WARN_MS = 30000

# ==== Custom CSS ====
# A short stylesheet tightens default Streamlit spacing and applies the
# project's sober colour palette to chat panels and priority badges. Each
# CSS rule has a comment explaining the visual outcome.
CUSTOM_CSS: str = """
<style>
/* Reduce vertical padding of the main container so the dashboard fits more above the fold. */
.block-container { padding-top: 1.6rem; padding-bottom: 1.6rem; }
/* Render priority badges as small rounded pills with white text for contrast. */
.priority-badge {
    display: inline-block; padding: 2px 9px; border-radius: 9px;
    color: #fff; font-size: 0.78rem; font-weight: 600;
    letter-spacing: 0.02em; text-transform: uppercase;
}
/* Constrain conversation history length so long chats remain scrollable rather than infinite. */
.chat-panel { max-height: 60vh; overflow-y: auto; }
/* Subtle background for sidebar status section to differentiate from controls. */
section[data-testid="stSidebar"] .pipeline-status {
    background: #f4f6fa; padding: 8px 10px; border-radius: 6px;
    margin-bottom: 10px; font-size: 0.88rem;
}
</style>
"""


# ==== Cached resource loaders ====

@st.cache_resource(show_spinner=False)
def load_orchestrator() -> dict[str, Any]:
    """Pre-load orchestrator dependencies into Streamlit's resource cache.

    The function does not return the LangGraph itself (the orchestrator
    builds and caches it internally) but a small dict describing the
    backing resources so that the sidebar status panel can show whether
    each dependency is healthy.

    Returns:
        Dict with `weights_ok`, `index_ok`, `api_key_ok`, `cuda_ok`.
    """
    import os
    import torch
    return {
        "weights_ok": YOLO_WEIGHTS.exists(),
        "index_ok": FAISS_INDEX_DIR.exists(),
        "api_key_ok": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
        "cuda_ok": torch.cuda.is_available(),
    }


# ==== Session state initialisation ====

def init_session_state() -> None:
    """Initialise every persistent key in `st.session_state` once per session.

    Streamlit re-runs the script on every interaction; idempotent
    initialisation here guarantees subsequent reruns find the keys
    populated.
    """
    defaults: dict[str, Any] = {
        "detection_history": [],
        "chat_history": [],
        "current_result": None,
        "current_image_bytes": None,
        "current_image_filename": None,
        "total_images_analysed": 0,
        "total_tokens_used": 0,
        "settings_version": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ==== Sidebar ====

def render_sidebar() -> dict[str, Any]:
    """Render the sidebar and return a settings dict for the orchestrator.

    Returns:
        Mapping consumed by run_pipeline's `settings` argument: yolo_conf,
        yolo_iou, yolo_max_det, top_k, score_threshold, show_chunks,
        enable_self_correction.
    """
    status = load_orchestrator()

    # Pipeline status panel — green check / red cross per dependency.
    with st.sidebar:
        st.markdown(
            """<div class="pipeline-status">
            <strong>Pipeline status</strong><br>
            """
            + ("&#10003; YOLO weights<br>" if status["weights_ok"] else "&#10007; YOLO weights missing<br>")
            + ("&#10003; FAISS index<br>" if status["index_ok"] else "&#10007; FAISS index missing<br>")
            + ("&#10003; OpenRouter API key<br>" if status["api_key_ok"] else "&#10007; OpenRouter API key missing<br>")
            + ("&#10003; CUDA available" if status["cuda_ok"] else "&#10007; CUDA unavailable")
            + "</div>",
            unsafe_allow_html=True,
        )

    # Detection sliders.
    with st.sidebar.expander("Detection settings", expanded=True):
        conf = st.slider("Confidence threshold", 0.10, 0.90, DEFAULT_CONF, 0.05)
        iou = st.slider("NMS IoU threshold", 0.30, 0.80, DEFAULT_IOU, 0.05)
        max_det = st.slider("Max detections", 1, 100, 50, 1)

    # RAG / agent settings.
    with st.sidebar.expander("RAG settings", expanded=True):
        top_k = st.slider("Top-K retrieved chunks", 1, 10, DEFAULT_TOPK, 1)
        threshold = st.slider("Score threshold", 0.0, 0.9, DEFAULT_THRESHOLD, 0.05)
        show_chunks = st.toggle("Show retrieved context", value=True)
        enable_loop = st.toggle("Enable self-correction loop", value=True)

    # Session-level controls.
    with st.sidebar.expander("Session", expanded=False):
        if st.button("Clear conversation history"):
            st.session_state.chat_history = []
            st.success("Conversation history cleared.")
        if st.button("Clear detection history"):
            st.session_state.detection_history = []
            st.success("Detection history cleared.")
        st.caption(f"Images analysed: {st.session_state.total_images_analysed}")
        st.caption(f"Tokens used (approx): {st.session_state.total_tokens_used}")

    # Footer with dissertation title.
    st.sidebar.markdown(
        "<hr><small>Agentic RAG-Augmented Vision Framework for Autonomous SAR<br>"
        "MSc Data Analytics dissertation, version 1.0</small>",
        unsafe_allow_html=True,
    )

    return {
        "yolo_conf": conf,
        "yolo_iou": iou,
        "yolo_max_det": max_det,
        "top_k": top_k,
        "score_threshold": threshold,
        "show_chunks": show_chunks,
        "enable_self_correction": enable_loop,
        "yolo_weights": str(YOLO_WEIGHTS),
        "index_dir": str(FAISS_INDEX_DIR),
    }


# ==== Top banner ====

def render_top_banner() -> None:
    """Render the title, subtitle, and persistent operational-honesty advisory."""
    st.title("Search and Rescue Coordinator Dashboard")
    st.caption(
        "Agentic RAG-Augmented Vision Framework — Decision Support for Drone-Based SAR Operations"
    )
    st.warning(
        "This system provides AI-generated assistance. All rescue decisions remain "
        "the responsibility of qualified human coordinators."
    )


# ==== Helper renderers ====

def priority_badge_html(priority: str) -> str:
    """Render a small coloured badge for a priority label.

    Args:
        priority: One of "high", "medium", "low", "none", or empty.

    Returns:
        HTML string with the badge.
    """
    colour = PRIORITY_COLOURS.get(priority, PRIORITY_COLOURS[""])
    label = (priority or "unset").upper()
    return f'<span class="priority-badge" style="background:{colour}">{label}</span>'


def format_latency_chart(latencies_ms: dict[str, float]) -> Any:
    """Build a horizontal bar chart of per-stage latencies.

    Args:
        latencies_ms: Mapping from stage name to milliseconds.

    Returns:
        matplotlib Figure ready for `st.pyplot`.
    """
    stages = [k for k in ("detection", "reasoning", "retrieval", "synthesis", "total") if k in latencies_ms]
    values = [latencies_ms[k] for k in stages]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.barh(stages, values, color=["#2A9D8F", "#264653", "#E9C46A", "#F4A261", "#6C757D"][:len(stages)])
    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.0f} ms", xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel("milliseconds")
    ax.set_title("Per-stage latency")
    fig.tight_layout()
    return fig


def build_session_report_markdown() -> str:
    """Compose a markdown export of the session's detection history.

    Returns:
        Markdown-formatted plain text suitable for st.download_button.
    """
    history = st.session_state.detection_history
    lines = ["# SAR Coordinator Session Report",
             f"Generated: {datetime.utcnow().isoformat()}Z", "",
             f"Total images analysed: {len(history)}", ""]
    for i, entry in enumerate(history, 1):
        result: PipelineResult = entry["result"]
        lines.append(f"## Image {i}: {entry['filename']}")
        lines.append(f"Timestamp: {entry['timestamp']}")
        lines.append(f"Detections: {len(result.detections)}")
        for d in result.detections:
            lines.append(f"- {d.class_name} (conf={d.confidence:.2f}, priority={d.priority})")
        lines.append("")
        lines.append("### Recommendation")
        lines.append(result.recommendation)
        lines.append("")
        if result.citations:
            lines.append("Citations: " + ", ".join(result.citations))
        lines.append("")
        lines.append("---")
    return "\n".join(lines)


# ==== Tab renderers ====

def render_detect_tab(settings: dict[str, Any]) -> None:
    """Render the primary 'Detect & Advise' workflow tab.

    Args:
        settings: Sidebar-derived settings dict.
    """
    col_left, col_right = st.columns([1, 1])

    # Left column: input controls and original image preview.
    with col_left:
        st.subheader("Input")
        uploaded = st.file_uploader(
            "Drone image (JPEG, PNG, TIFF, max 10 MB)",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            accept_multiple_files=False,
        )
        operator_query = st.text_area(
            "Operational query (optional)",
            placeholder="e.g. person reportedly trapped near collapsed wall",
            height=80,
        )
        analyse_clicked = st.button(
            "Analyse",
            type="primary",
            disabled=uploaded is None,
        )

        # Cache the raw bytes so re-runs on slider changes don't re-upload.
        if uploaded is not None:
            st.session_state.current_image_bytes = uploaded.read()
            st.session_state.current_image_filename = uploaded.name
            uploaded.seek(0)
            try:
                preview = load_image_from_bytes(st.session_state.current_image_bytes)
                st.image(preview, caption=f"{uploaded.name} ({preview.size[0]}x{preview.size[1]})", use_container_width=True)
            except ValueError as exc:
                st.error(f"Could not decode image: {exc}")

    # Right column: results pane.
    with col_right:
        st.subheader("Output")
        if analyse_clicked and st.session_state.current_image_bytes:
            try:
                image = load_image_from_bytes(st.session_state.current_image_bytes)
            except ValueError as exc:
                st.error(f"Image decode error: {exc}")
                return
            with st.spinner("Running agentic pipeline..."):
                try:
                    result = run_pipeline(
                        image=image,
                        query=operator_query if operator_query.strip() else None,
                        history=st.session_state.chat_history[-8:],
                        settings=settings,
                    )
                except Exception as exc:
                    st.error(f"Pipeline failed: {type(exc).__name__}: {exc}")
                    return
            st.session_state.current_result = result
            st.session_state.total_images_analysed += 1
            # Update token counter from agent_trace.
            for trace in result.agent_trace:
                st.session_state.total_tokens_used += int(trace.get("tokens_in", 0) or 0) + int(trace.get("tokens_out", 0) or 0)
            st.session_state.detection_history.append({
                "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
                "filename": st.session_state.current_image_filename,
                "result": result,
            })

        result: PipelineResult | None = st.session_state.current_result
        if result is None:
            st.info("Upload an image and click 'Analyse' to see results here.")
            return

        # Annotated image.
        if result.annotated_image is not None:
            st.image(result.annotated_image, caption="Annotated detections", use_container_width=True)

        # Metrics row.
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total detections", len(result.detections))
        c2.metric("High priority", sum(1 for d in result.detections if d.priority == "high"))
        c3.metric("Medium priority", sum(1 for d in result.detections if d.priority == "medium"))
        total_ms = result.latencies_ms.get("total", 0)
        c4.metric("Total latency (ms)", f"{total_ms:.0f}")
        if total_ms > LATENCY_WARN_MS:
            st.warning(f"Total latency exceeds the {LATENCY_WARN_MS//1000} s NFR target.")

        # Detection table.
        if result.detections:
            df = pd.DataFrame([
                {
                    "index": i,
                    "class": d.class_name,
                    "confidence": f"{d.confidence*100:.2f}%",
                    "priority": d.priority,
                    "bbox_xyxy": tuple(round(v, 1) for v in d.bbox_xyxy),
                }
                for i, d in enumerate(result.detections)
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)

        # Triage rationale expander.
        if result.triage_summary:
            with st.expander("Triage reasoning"):
                st.write(result.triage_summary)

        # Recommendation.
        st.subheader("Recommended actions")
        if result.recommendation:
            st.markdown(result.recommendation)
        else:
            st.info("No recommendation produced.")

        # Citations.
        if result.citations:
            st.markdown("**Sources cited:** " + ", ".join(f"`{c}`" for c in result.citations))
        else:
            st.warning("No sources cited — interpret recommendation with caution.")

        # Retrieved chunks expander (toggle-able from sidebar).
        if settings.get("show_chunks") and result.retrieved_chunks:
            with st.expander("Retrieved context"):
                for i, chunk in enumerate(result.retrieved_chunks, 1):
                    st.markdown(
                        f"**Chunk {i}** — `{chunk.source}` (score {chunk.score:.3f})\n\n"
                        f"> {chunk.text.strip()}"
                    )

        # Latency chart.
        st.pyplot(format_latency_chart(result.latencies_ms))


def render_history_tab() -> None:
    """Render the detection history tab with paginated table and full-record drill-down."""
    history = st.session_state.detection_history
    if not history:
        st.info("No images analysed yet in this session.")
        return

    rows = []
    for i, entry in enumerate(history):
        result: PipelineResult = entry["result"]
        rows.append({
            "index": i,
            "timestamp": entry["timestamp"],
            "filename": entry["filename"],
            "detections": len(result.detections),
            "high_priority": sum(1 for d in result.detections if d.priority == "high"),
            "total_ms": result.latencies_ms.get("total", 0),
            "recommendation_snippet": (result.recommendation[:80] + "...") if result.recommendation else "",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    sel = st.selectbox(
        "Select a record to view full detail",
        options=list(range(len(history))),
        format_func=lambda i: f"#{i} — {history[i]['filename']} @ {history[i]['timestamp']}",
    )
    if sel is not None:
        result: PipelineResult = history[sel]["result"]
        with st.expander("Full record", expanded=True):
            if result.annotated_image is not None:
                st.image(result.annotated_image, use_container_width=True)
            st.markdown("**Recommendation**")
            st.markdown(result.recommendation or "_(empty)_")
            if result.citations:
                st.markdown("**Citations:** " + ", ".join(f"`{c}`" for c in result.citations))

    st.download_button(
        label="Export session report",
        data=build_session_report_markdown(),
        file_name=f"sar_session_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
    )


def render_chat_tab(settings: dict[str, Any]) -> None:
    """Render the conversational follow-up tab."""
    if st.session_state.current_image_bytes is None:
        st.info("Run a detection in the 'Detect & Advise' tab first to enable contextual follow-up.")
        return

    # Replay chat history.
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            sources = msg.get("sources") or []
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"- `{s}`")

    # Chat input.
    user_text = st.chat_input("Ask a follow-up question about the current image...")
    if user_text:
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_text,
            "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
        })
        with st.chat_message("user"):
            st.write(user_text)
        # Run a new pipeline pass conditioned on the current image and history.
        try:
            image = load_image_from_bytes(st.session_state.current_image_bytes)
        except ValueError as exc:
            st.error(f"Image decode error: {exc}")
            return
        with st.spinner("Thinking..."):
            try:
                result = run_pipeline(
                    image=image,
                    query=user_text,
                    history=st.session_state.chat_history[-8:],
                    settings=settings,
                )
            except Exception as exc:
                st.error(f"Pipeline failed: {type(exc).__name__}: {exc}")
                return
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result.recommendation or "(no recommendation)",
            "sources": result.citations,
            "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
        })
        st.session_state.current_result = result
        with st.chat_message("assistant"):
            st.write(result.recommendation or "(no recommendation)")
            if result.citations:
                with st.expander("Sources"):
                    for s in result.citations:
                        st.markdown(f"- `{s}`")


def render_trace_tab() -> None:
    """Render the LangGraph agent trace for the most-recent run."""
    result: PipelineResult | None = st.session_state.current_result
    if result is None:
        st.info("Run a detection in the 'Detect & Advise' tab to populate the trace.")
        return

    for i, step in enumerate(result.agent_trace, 1):
        node = step.get("node", "?")
        dt = step.get("duration_ms", 0)
        with st.expander(f"Step {i}: {node} — {dt:.0f} ms", expanded=(i == 1)):
            st.json(step)

    # Static graphviz of the LangGraph topology with the executed path highlighted.
    nodes = ["detection", "reasoning", "retrieval", "synthesis", "no_detection_terminal", "END"]
    executed = {step.get("node") for step in result.agent_trace}
    src_lines = ["digraph G {", '  rankdir=LR;', '  node [shape=box, style=rounded];']
    for n in nodes:
        colour = "#2A9D8F" if n in executed else "#CCCCCC"
        src_lines.append(f'  "{n}" [color="{colour}"];')
    src_lines += [
        '  "detection" -> "reasoning";',
        '  "detection" -> "no_detection_terminal";',
        '  "reasoning" -> "retrieval";',
        '  "retrieval" -> "synthesis";',
        '  "synthesis" -> "reasoning" [label="loop"];',
        '  "synthesis" -> "END";',
        '  "no_detection_terminal" -> "END";',
        "}",
    ]
    st.graphviz_chart("\n".join(src_lines))


def render_about_tab() -> None:
    """Render the About tab with dissertation details and acknowledgements."""
    st.markdown("""
### Project

**Title:** An Agentic RAG-Augmented Vision Framework for Autonomous Search and Rescue:
Integrating Reasoning-Driven Object Detection with Context-Aware Situational Intelligence

**Programme:** MSc Data Analytics

### System overview

The system pipelines four stages: (1) a fine-tuned YOLOv11 detector classifying drone-imaged
human postures, (2) a triage reasoning agent that assigns rescue priorities and reformulates
the operator's question into a retrieval query, (3) a FAISS vector retrieval over a six-document
SAR knowledge base, and (4) a synthesis agent that produces a citation-backed recommendation
or signals that retrieved context is insufficient and triggers a self-correction loop.
""")

    # Static graphviz for the system architecture.
    arch = """
    digraph G {
        rankdir=LR;
        node [shape=box, style=rounded];
        "Drone image" -> "Detection";
        "Detection" -> "Reasoning / Triage";
        "Reasoning / Triage" -> "Retrieval";
        "Retrieval" -> "Synthesis";
        "Synthesis" -> "Coordinator";
        "Synthesis" -> "Reasoning / Triage" [label="self-correction"];
    }
    """
    st.graphviz_chart(arch)

    # Component versions read at runtime.
    import torch as _torch
    import ultralytics as _ult
    import langchain as _lc
    import streamlit as _st
    versions_df = pd.DataFrame([
        ("PyTorch", _torch.__version__),
        ("CUDA", _torch.version.cuda or "n/a"),
        ("Ultralytics", _ult.__version__),
        ("LangChain", _lc.__version__),
        ("Streamlit", _st.__version__),
    ], columns=["Component", "Version"])
    st.dataframe(versions_df, use_container_width=True, hide_index=True)

    st.markdown("""
### Dataset

Trained on the **SARD 2 — Search And Rescue Dataset, Extra Classes** (Kaggle:
nikolasgegenava/sard-2-search-and-rescue-dataset-extra-classes). The collection extends the
original SARD dataset by Sambolek and Ivasic-Kos (IEEE DataPort, 2021) with additional
human-movement and posture classes for SAR scenarios.

### Licences and attribution

- Ultralytics YOLOv11 — AGPL-3.0
- LangChain and LangGraph — MIT
- HuggingFace Transformers and sentence-transformers — Apache 2.0
- FAISS — MIT
- Streamlit — Apache 2.0

### Limitations and ethical use

The detector and the agent recommendations are derived from a curated training corpus and a
small expert-authored knowledge base. They are intended as decision support only. The
system must not be used as a substitute for qualified human SAR coordinators, paramedic
ground assessment, or licensed rescue-operations decision authority. Any deployment of the
system in a live environment requires an oversight protocol agreed with the relevant
incident command authority.
""")


# ==== Main ====

def main() -> None:
    """Entry point: configure page, render top banner, sidebar, and tab pane."""
    st.set_page_config(
        page_title="SAR Coordinator Dashboard",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    init_session_state()
    render_top_banner()
    settings = render_sidebar()

    tab_detect, tab_history, tab_chat, tab_trace, tab_about = st.tabs(
        ["Detect & Advise", "Detection History", "Conversation", "Pipeline Trace", "About"]
    )
    with tab_detect:
        render_detect_tab(settings)
    with tab_history:
        render_history_tab()
    with tab_chat:
        render_chat_tab(settings)
    with tab_trace:
        render_trace_tab()
    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
