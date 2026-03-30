from __future__ import annotations

from typing import Any

import numpy as np


def evaluate_sample_quality(
    *,
    detection_success: bool,
    pnp_success: bool,
    camera_point_m: np.ndarray | None,
    sonar_distance_m: float | None,
    sonar_confidence: float | None,
    sonar_confidence_threshold: float,
    sonar_min_range_m: float,
    sonar_max_range_m: float,
    selected_peak_distance_m: float | None,
    peak_status: str,
    config: dict[str, Any],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    if not detection_success:
        reasons.append("sphere_detection_failed")
    if not pnp_success:
        reasons.append("pnp_failed")
    if camera_point_m is None:
        reasons.append("camera_point_missing")

    if sonar_confidence is None or sonar_confidence < sonar_confidence_threshold:
        reasons.append("low_sonar_confidence")

    if sonar_distance_m is None:
        reasons.append("sonar_distance_missing")
    elif not (sonar_min_range_m <= sonar_distance_m <= sonar_max_range_m):
        reasons.append("sonar_distance_out_of_range")

    if camera_point_m is not None:
        camera_range = float(np.linalg.norm(camera_point_m))
        if camera_range < float(config.get("min_camera_range_m", 0.4)):
            reasons.append("camera_range_too_small")
        if camera_range > float(config.get("max_camera_range_m", 1.5)):
            reasons.append("camera_range_too_large")

    if config.get("require_profile_match", True):
        if selected_peak_distance_m is None:
            reasons.append("profile_peak_missing")
        elif sonar_distance_m is not None:
            max_delta = float(config.get("max_report_vs_peak_delta_m", 0.25))
            if abs(selected_peak_distance_m - sonar_distance_m) > max_delta:
                reasons.append("reported_distance_vs_peak_mismatch")

    if peak_status in {"suspicious", "bottom_dominant"}:
        reasons.append(f"profile_status_{peak_status}")

    return len(reasons) == 0, reasons
