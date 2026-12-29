"""Detection node for the SAR LangGraph orchestrator.

This agent runs YOLOv11 inference on the input drone image, populates a list
of `Detection` objects in the pipeline state, and produces an annotated
image with bounding boxes drawn server-side. The trained weights produced
by Phase 1 are loaded lazily and cached at module level so subsequent calls
in the same process reuse the model without paying the load cost twice.

Public API:
    Detection dataclass.
    detection_node(state) -> state.

Side effects:
    None on disk. The module-level cache of the YOLO model is populated on
    first invocation.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Default path for the Phase 1 fine-tuned YOLOv11n weights.
DEFAULT_WEIGHTS_PATH: Path = Path("models/yolov11_sar_best.pt")

# Default confidence threshold for inference. Detections below this score
# are dropped before the reasoning agent sees them; the threshold is
# adjustable from the Streamlit sidebar to expose the trade-off between
# recall and precision to the operator.
DEFAULT_CONFIDENCE: float = 0.25

# Default IoU threshold for non-maximum suppression. The COCO-default value
# of 0.5 works well at this scale; raising it produces tighter boxes,
# lowering it merges nearby boxes more aggressively.
DEFAULT_IOU: float = 0.5

# Module-level YOLO cache. The model is loaded the first time
# `_get_model` is called and reused thereafter so the Streamlit and
# notebook callers do not pay the load cost on each request.
_MODEL_CACHE: dict[str, Any] = {}


@dataclass
class Detection:
    """A single detected human posture.

    Attributes:
        class_id: Integer class index from the trained model's taxonomy.
        class_name: Human-readable class name from the model's `names` map.
        confidence: Detection confidence in [0, 1].
        bbox_xyxy: Pixel-space bounding box (x1, y1, x2, y2).
        priority: Triage priority assigned later by the reasoning agent.
            One of "high", "medium", "low", "none". Empty until the
            reasoning agent runs.
    """

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    priority: str = ""


def _get_model(weights_path: Path) -> Any:
    """Load (or return cached) YOLO model for the given weights path.

    Args:
        weights_path: Path to the fine-tuned `.pt` file.

    Returns:
        Ultralytics YOLO model instance ready for inference.

    Raises:
        FileNotFoundError: if the weights file does not exist.
        RuntimeError: if model construction fails for any other reason.
    """
    weights_path = Path(weights_path)
    key = str(weights_path.resolve())
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if not weights_path.exists():
        raise FileNotFoundError(
            f"YOLO weights not found at {weights_path}. "
            "Run Phase 1 (notebooks/02_yolo_training_eda.ipynb) first."
        )

    # Local imports defer ultralytics + torch loading until first use.
    from ultralytics import YOLO

    try:
        model = YOLO(str(weights_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to load YOLO weights {weights_path}: {exc}") from exc
    _MODEL_CACHE[key] = model
    return model


def _draw_annotations(
    image: Any,
    detections: list[Detection],
    palette: dict[str, tuple[int, int, int]] | None = None,
) -> Any:
    """Render bounding boxes with class label and confidence onto a PIL image.

    The function never modifies the input image; it returns a new PIL
    Image with annotations drawn. Colour selection follows the project
    palette (high=red, medium=amber, low=green, none=grey, unassigned=blue).

    Args:
        image: PIL image to annotate.
        detections: Sequence of Detection objects in the same coordinate
            system as `image`.
        palette: Optional priority->RGB mapping; if None the project
            default palette is used.

    Returns:
        New PIL.Image with annotations drawn.
    """
    # Local imports keep this module importable even where Pillow is not
    # yet installed at module-load time.
    from PIL import Image, ImageDraw, ImageFont

    if palette is None:
        palette = {
            "high": (215, 38, 61),
            "medium": (244, 162, 97),
            "low": (42, 157, 143),
            "none": (108, 117, 125),
            "": (0, 102, 204),  # Blue for not-yet-prioritised detections.
        }

    # Convert and copy so the caller's original image is never mutated.
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    # Try to use a default truetype font; fall back to bitmap if unavailable.
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        colour = palette.get(det.priority, palette[""])
        # Draw the rectangle outline with a 3-pixel-wide stroke.
        draw.rectangle([(x1, y1), (x2, y2)], outline=colour, width=3)
        label = f"{det.class_name} {det.confidence:.2f}"
        if det.priority:
            label = f"{label} [{det.priority}]"
        # Compute text bounding box for the filled label background; older
        # Pillow versions lack textbbox so we fall back to textsize.
        try:
            tx0, ty0, tx1, ty1 = draw.textbbox((x1, max(0, y1 - 18)), label, font=font)
            draw.rectangle([(tx0 - 2, ty0 - 1), (tx1 + 2, ty1 + 1)], fill=colour)
        except AttributeError:
            tw, th = draw.textsize(label, font=font)
            tx0, ty0 = x1, max(0, y1 - 18)
            draw.rectangle([(tx0 - 2, ty0 - 1), (tx0 + tw + 2, ty0 + th + 1)], fill=colour)
        draw.text((x1, max(0, y1 - 18)), label, fill=(255, 255, 255), font=font)

    return annotated


def detection_node(state: dict) -> dict:
    """Run YOLOv11 inference and update the pipeline state.

    Reads:
        state["image"] (PIL.Image), state.get("settings") for confidence
        and IoU overrides.

    Writes:
        state["detections"]: list[Detection]
        state["annotated_image"]: PIL.Image
        state["latencies_ms"]["detection"]: float
        state["agent_trace"]: list[dict] (entry appended)

    Args:
        state: LangGraph pipeline state dictionary.

    Returns:
        The same `state` dictionary with the keys above populated.

    Raises:
        FileNotFoundError: if the YOLO weights file is missing.
        RuntimeError: if inference fails for any other reason.
    """
    settings = state.get("settings") or {}
    weights_path = Path(settings.get("yolo_weights", DEFAULT_WEIGHTS_PATH))
    conf = float(settings.get("yolo_conf", DEFAULT_CONFIDENCE))
    iou = float(settings.get("yolo_iou", DEFAULT_IOU))
    image = state["image"]

    model = _get_model(weights_path)

    # Inference uses the GPU when CUDA is available; ultralytics handles the
    # device selection automatically when `device=0` is passed via training,
    # and reuses the model's loaded device for predict.
    start = time.perf_counter()
    try:
        results = model.predict(
            image,
            imgsz=640,
            conf=conf,
            iou=iou,
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(f"YOLO inference failed: {exc}") from exc
    latency_ms = (time.perf_counter() - start) * 1000

    detections: list[Detection] = []
    if results and results[0].boxes is not None:
        # Names are loaded from the model's metadata so the system never
        # hardcodes class names; this preserves the dissertation's
        # configurability across YOLO retrains.
        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=str(names.get(cls_id, f"class_{cls_id}")),
                    confidence=confidence,
                    bbox_xyxy=tuple(float(v) for v in xyxy),
                    priority="",
                )
            )

    annotated = _draw_annotations(image, detections)

    # Mutate state with the detection outputs and trace entry.
    state["detections"] = detections
    state["annotated_image"] = annotated
    state.setdefault("latencies_ms", {})["detection"] = round(latency_ms, 2)
    state.setdefault("agent_trace", []).append({
        "node": "detection",
        "duration_ms": round(latency_ms, 2),
        "input_summary": f"image size {image.size}, conf={conf}, iou={iou}",
        "output_summary": f"{len(detections)} detections",
    })
    return state
