# SAR Agentic RAG Vision Framework

Dissertation codebase for an agentic search-and-rescue (SAR) system that combines YOLO-based detection, a retrieval-augmented generation (RAG) knowledge base, multi-agent reasoning, and a Streamlit dashboard.

## Structure

- `app/` — Streamlit dashboard
- `src/detection/` — YOLO inference
- `src/rag/` — knowledge-base ingestion and retrieval
- `src/agents/` — detection, retrieval, reasoning, and synthesis agents, plus the orchestrator
- `src/llm/` — OpenRouter client
- `src/utils/` — image utilities
- `knowledge_base/` — SAR protocols, triage, terrain, equipment, and related guidance used by the RAG pipeline
- `notebooks/` — YOLO training/EDA, RAG ingestion test, and end-to-end pipeline test notebooks (outputs stripped to keep the repository small)
- `notebooks/runs/detect/sar_yolov11/` — training arguments and results
- `models/yolov11_sar_best.pt` — trained YOLOv11 SAR detection model weights
- `docs/Dissertation_Report.pdf` — final dissertation report

## Setup

Create and activate a virtual environment, then install the pinned dependencies:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Set your OpenRouter API key in a local `.env` file (see `.env.example`):

```text
OPENROUTER_API_KEY=your_key_here
```

## Run

```powershell
venv\Scripts\activate
streamlit run app/streamlit_app.py
```

## Not included in this repository

The dataset images, the local `venv/`, base model weights, generated vector-store files, and training batch images are not committed. They are large or generated locally; recreate the environment from `requirements.txt` and supply the dataset locally before running the full pipeline. The trained SAR model weights are included under `models/`.
