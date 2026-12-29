"""Image utility helpers shared across the SAR agentic pipeline.

This module collects small image-handling helpers used by the orchestrator
and the Streamlit dashboard. Keeping them here avoids duplication and
keeps the agent modules focused on their core responsibilities.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any


def load_image_from_bytes(buf: bytes) -> Any:
    """Decode raw image bytes into a PIL.Image in RGB mode.

    Args:
        buf: Raw bytes of a JPEG, PNG, or TIFF file.

    Returns:
        PIL.Image in RGB colour mode.

    Raises:
        ValueError: if the bytes cannot be decoded as a known image format.
    """
    # Local import to keep top-of-file imports light.
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(buf))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Image bytes could not be decoded") from exc
    return img.convert("RGB")


def load_image_from_path(path: Path) -> Any:
    """Load an image from disk and return a PIL.Image in RGB mode.

    Args:
        path: Filesystem path to an image file.

    Returns:
        PIL.Image in RGB.
    """
    from PIL import Image

    return Image.open(Path(path)).convert("RGB")
