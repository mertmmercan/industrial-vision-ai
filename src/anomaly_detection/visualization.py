"""Heatmap overlays and deterministic defect localisation from the anomaly map.

Location / bounding box come from the anomaly detector, not from the VLM, so they are measurable
and cannot be manipulated by text inside the image.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

_ROWS = ("upper", "middle", "lower")
_COLS = ("left", "center", "right")


@dataclass(frozen=True)
class DefectRegion:
    location: str                       # e.g. "upper_right"
    bbox: tuple[int, int, int, int]     # x, y, width, height in original pixels
    area_ratio: float                   # fraction of the image covered by the region


def grid_location(cx: float, cy: float, width: int, height: int) -> str:
    col = _COLS[min(2, int(3 * cx / max(width, 1)))]
    row = _ROWS[min(2, int(3 * cy / max(height, 1)))]
    if row == "middle" and col == "center":
        return "center"
    return f"{row}_{col}"


def locate_defect(anomaly_map: np.ndarray, threshold: float) -> DefectRegion | None:
    """Largest connected region above ``threshold``; falls back to the peak if none."""
    h, w = anomaly_map.shape
    mask = (anomaly_map >= threshold).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = (int(v) for v in stats[idx, :5])
    # Location = centre of the region's hottest core. The plain centroid can fall outside a curved
    # region (e.g. a crescent-shaped crack would be reported as "center").
    in_region = labels == idx
    core = in_region & (anomaly_map >= 0.9 * float(anomaly_map[in_region].max()))
    ys, xs = np.nonzero(core)
    cx, cy = float(xs.mean()), float(ys.mean())
    return DefectRegion(
        location=grid_location(cx, cy, w, h),
        bbox=(x, y, bw, bh),
        area_ratio=round(area / float(h * w), 5),  # the reported region only, like bbox
    )


def peak_location(anomaly_map: np.ndarray) -> str:
    h, w = anomaly_map.shape
    cy, cx = np.unravel_index(int(np.argmax(anomaly_map)), anomaly_map.shape)
    return grid_location(cx, cy, w, h)


def outline_region(image: Image.Image, region: DefectRegion | None) -> Image.Image:
    """Original colours with only a thin box: gives the VLM context without heatmap colours,
    which it otherwise mistakes for discoloration / contamination on the product."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    if region is not None:
        x, y, bw, bh = region.bbox
        thickness = max(2, round(max(rgb.shape[:2]) / 400))
        cv2.rectangle(rgb, (x, y), (x + bw, y + bh), (0, 255, 0), thickness)
    return Image.fromarray(rgb)


def crop_region(image: Image.Image, region: DefectRegion | None, margin: float = 0.25,
                min_size: int = 224) -> Image.Image:
    """Zoomed crop of the defect region (with margin) from the original image."""
    w, h = image.size
    if region is None:
        return image
    x, y, bw, bh = region.bbox
    side = max(bw, bh, min_size) * (1 + 2 * margin)
    cx, cy = x + bw / 2, y + bh / 2
    left = int(max(0, min(cx - side / 2, w - side)))
    top = int(max(0, min(cy - side / 2, h - side)))
    right, bottom = int(min(w, left + side)), int(min(h, top + side))
    return image.crop((left, top, right, bottom))


def heatmap_overlay(image: Image.Image, anomaly_map: np.ndarray, alpha: float = 0.45,
                    region: DefectRegion | None = None) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    heat = (np.clip(anomaly_map, 0, 1) * 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb, 1 - alpha, heat_rgb, alpha, 0)
    if region is not None:
        x, y, bw, bh = region.bbox
        thickness = max(2, round(max(rgb.shape[:2]) / 300))
        cv2.rectangle(blended, (x, y), (x + bw, y + bh), (255, 255, 255), thickness)
    return Image.fromarray(blended)
