from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SphereDetection:
    success: bool
    center_xy: tuple[float, float] | None
    radius_px: float | None
    contour_area: float | None
    circularity: float | None
    method: str
    debug: dict[str, Any]


class SphereDetector:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def detect(self, image_bgr: np.ndarray) -> SphereDetection:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur_kernel = int(self.config.get("blur_kernel", 7))
        blur_kernel = blur_kernel + 1 if blur_kernel % 2 == 0 else blur_kernel
        blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)

        dark_threshold = int(self.config.get("dark_mask_threshold", 85))
        _, dark_mask = cv2.threshold(blurred, dark_threshold, 255, cv2.THRESH_BINARY_INV)

        block_size = int(self.config.get("adaptive_threshold_block_size", 41))
        block_size = block_size + 1 if block_size % 2 == 0 else block_size
        adaptive = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            int(self.config.get("adaptive_threshold_c", 7)),
        )

        combined = cv2.bitwise_and(dark_mask, adaptive)
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_radius = float(self.config.get("min_radius_px", 10))
        max_radius = float(self.config.get("max_radius_px", 250))
        min_circularity = float(self.config.get("min_circularity", 0.65))

        best = None
        best_score = -1.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area <= 0.0:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0.0:
                continue
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < min_radius or radius > max_radius:
                continue
            if circularity < min_circularity:
                continue
            score = circularity * area
            if score > best_score:
                best_score = score
                best = (cx, cy, radius, area, circularity)

        if best is None:
            return SphereDetection(
                success=False,
                center_xy=None,
                radius_px=None,
                contour_area=None,
                circularity=None,
                method="contour_threshold",
                debug={"num_contours": len(contours)},
            )

        cx, cy, radius, area, circularity = best
        return SphereDetection(
            success=True,
            center_xy=(float(cx), float(cy)),
            radius_px=float(radius),
            contour_area=float(area),
            circularity=float(circularity),
            method="contour_threshold",
            debug={"num_contours": len(contours)},
        )
