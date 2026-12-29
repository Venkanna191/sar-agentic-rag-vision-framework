"""Standalone YOLO inference helper.

This module exposes a thin convenience wrapper around the trained YOLOv11
weights for use outside the LangGraph orchestrator. It re-exports the
`Detection` dataclass and the cached model loader from the detection
agent so that ad-hoc analysis code can perform inference without instantiating
the full agent state machinery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.agents.detection_agent import (
    Detection,
    DEFAULT_WEIGHTS_PATH,
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU,
    _draw_annotations,
    _get_model,
)


def detect(
    image: Any,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    confidence: float = DEFAULT_CONFIDENCE,
    iou: float = DEFAULT_IOU,
    return_annotated: bool = True,
) -> tuple[list[Detection], Any]:
    """Run YOLO inference on a single image.

    Args:
        image: PIL.Image to run inference on.
        weights_path: Path to the trained `.pt` weights.
        confidence: Detection confidence threshold.
        iou: NMS IoU threshold.
        return_annotated: Whether to draw bounding boxes on a copy of the
            image for visualisation.

    Returns:
        Tuple of (list of Detection, annotated image or None if
        return_annotated is False).
    """
    model = _get_model(Path(weights_path))
    results = model.predict(
        image,
        imgsz=640,
        conf=confidence,
        iou=iou,
        verbose=False,
    )
    detections: list[Detection] = []
    if results and results[0].boxes is not None:
        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            confidence_val = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=str(names.get(cls_id, f"class_{cls_id}")),
                    confidence=confidence_val,
                    bbox_xyxy=tuple(float(v) for v in xyxy),
                    priority="",
                )
            )
    annotated = _draw_annotations(image, detections) if return_annotated else None
    return detections, annotated
