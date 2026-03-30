from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from src.utils.math3d import degrees, direction_from_yaw_pitch, radians


@dataclass
class ExtrinsicSolveResult:
    success: bool
    translation_m: list[float]
    yaw_deg: float
    pitch_deg: float
    direction_camera_frame: list[float]
    mean_abs_residual_m: float
    rms_residual_m: float
    residuals_m: list[float]
    num_samples: int
    optimizer_status: int
    optimizer_message: str


def _sample_distance(sample: dict[str, Any], use_selected_peak_distance: bool) -> float | None:
    if use_selected_peak_distance:
        selected = sample.get("sonar_peak_analysis", {}).get("selected_peak")
        if selected is not None:
            return float(selected["distance_m"])
    distance = sample.get("sonar", {}).get("distance_m")
    return None if distance is None else float(distance)


def solve_extrinsic(samples: list[dict[str, Any]], sonar_config: dict[str, Any], calib_config: dict[str, Any]) -> ExtrinsicSolveResult:
    extrinsic_cfg = calib_config["extrinsic"]
    initial_translation = np.asarray(extrinsic_cfg["initial_guess"]["translation_m"], dtype=float)
    initial_yaw = radians(float(extrinsic_cfg["initial_guess"]["yaw_deg"]))
    initial_pitch = radians(float(extrinsic_cfg["initial_guess"]["pitch_deg"]))
    use_selected_peak = bool(extrinsic_cfg.get("use_selected_peak_distance", True))
    beam_half_angle_rad = np.deg2rad(float(sonar_config["beam"]["full_angle_deg"]) / 2.0)
    beam_penalty_weight = float(extrinsic_cfg.get("beam_penalty_weight", 0.5))

    camera_points: list[np.ndarray] = []
    ranges: list[float] = []
    for sample in samples:
        distance = _sample_distance(sample, use_selected_peak)
        point = sample.get("camera_sphere_center_m")
        if point is None or distance is None:
            continue
        camera_points.append(np.asarray(point, dtype=float))
        ranges.append(distance)

    if len(camera_points) < 4:
        raise ValueError("Need at least 4 accepted samples with camera points and sonar distances.")

    points = np.vstack(camera_points)
    ranges_np = np.asarray(ranges, dtype=float)

    lower = np.array(
        list(extrinsic_cfg["translation_bounds_m"]["min"])
        + [radians(float(extrinsic_cfg["yaw_bounds_deg"][0])), radians(float(extrinsic_cfg["pitch_bounds_deg"][0]))],
        dtype=float,
    )
    upper = np.array(
        list(extrinsic_cfg["translation_bounds_m"]["max"])
        + [radians(float(extrinsic_cfg["yaw_bounds_deg"][1])), radians(float(extrinsic_cfg["pitch_bounds_deg"][1]))],
        dtype=float,
    )
    x0 = np.array(list(initial_translation) + [initial_yaw, initial_pitch], dtype=float)

    def residual_fn(params: np.ndarray) -> np.ndarray:
        translation = params[:3]
        yaw = params[3]
        pitch = params[4]
        direction = direction_from_yaw_pitch(yaw, pitch)

        vectors = points - translation[None, :]
        geometric_ranges = np.linalg.norm(vectors, axis=1)
        range_residuals = geometric_ranges - ranges_np

        dot = np.clip(np.sum(vectors * direction[None, :], axis=1) / np.maximum(geometric_ranges, 1e-8), -1.0, 1.0)
        angles = np.arccos(dot)
        beam_violations = np.maximum(0.0, angles - beam_half_angle_rad)
        beam_penalty = beam_penalty_weight * beam_violations
        return np.concatenate([range_residuals, beam_penalty])

    result = least_squares(residual_fn, x0=x0, bounds=(lower, upper), method="trf")
    translation = result.x[:3]
    yaw = result.x[3]
    pitch = result.x[4]
    direction = direction_from_yaw_pitch(yaw, pitch)

    vectors = points - translation[None, :]
    fitted_ranges = np.linalg.norm(vectors, axis=1)
    residuals = (fitted_ranges - ranges_np).astype(float)

    return ExtrinsicSolveResult(
        success=bool(result.success),
        translation_m=translation.tolist(),
        yaw_deg=degrees(yaw),
        pitch_deg=degrees(pitch),
        direction_camera_frame=direction.tolist(),
        mean_abs_residual_m=float(np.mean(np.abs(residuals))),
        rms_residual_m=float(np.sqrt(np.mean(np.square(residuals)))),
        residuals_m=residuals.tolist(),
        num_samples=int(len(points)),
        optimizer_status=int(result.status),
        optimizer_message=str(result.message),
    )
