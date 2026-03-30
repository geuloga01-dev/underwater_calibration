from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.calibration.pnp import estimate_sphere_center_from_circle
from src.calibration.sample_filter import evaluate_sample_quality
from src.calibration.visualization import save_acceptance_plot, save_overlay, save_profile_plot
from src.camera.intrinsics import CameraModel
from src.detection.sphere_detector import SphereDetector
from src.sonar.peak_analysis import detect_profile_peaks, select_profile_peak
from src.utils.io import (
    append_jsonl,
    ensure_session_dirs,
    find_nearest_measurement,
    load_frames_csv,
    load_sonar_jsonl,
    reset_file,
    write_json,
)
from src.utils.logging_utils import get_logger


LOGGER = get_logger("pipeline")


def run_session_pipeline(
    session_dir: Path,
    camera: CameraModel,
    sonar_config: dict[str, Any],
    calib_config: dict[str, Any],
) -> dict[str, Any]:
    paths = ensure_session_dirs(session_dir)
    frames = load_frames_csv(paths["metadata"] / "frames.csv")
    measurements = load_sonar_jsonl(paths["sonar"] / "measurements.jsonl")
    detector = SphereDetector(calib_config["detection"])

    max_dt = float(calib_config["sync"]["max_time_delta_sec"])
    sphere_diameter_m = float(calib_config["sphere"]["diameter_m"])
    sonar_cfg = sonar_config["sonar"]

    accepted_path = paths["metadata"] / "accepted_samples.jsonl"
    rejected_path = paths["metadata"] / "rejected_samples.jsonl"
    summary_path = paths["metadata"] / "session_summary.json"
    all_samples: list[dict[str, Any]] = []
    reset_file(accepted_path)
    reset_file(rejected_path)

    for index, frame in enumerate(frames):
        measurement, dt = find_nearest_measurement(frame["timestamp_sec"], measurements, max_dt)
        if measurement is None:
            sample = {
                "sample_id": frame["frame_id"],
                "accepted": False,
                "reasons": ["no_synced_sonar_measurement"],
                "frame": frame,
                "camera_sphere_center_m": None,
            }
            append_jsonl(rejected_path, sample)
            all_samples.append(sample)
            continue

        image_path = session_dir / frame["image_path"]
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            sample = {
                "sample_id": frame["frame_id"],
                "accepted": False,
                "reasons": ["image_read_failed"],
                "frame": frame,
                "camera_sphere_center_m": None,
            }
            append_jsonl(rejected_path, sample)
            all_samples.append(sample)
            continue

        detection = detector.detect(image_bgr)
        pnp = (
            estimate_sphere_center_from_circle(detection.center_xy, detection.radius_px, sphere_diameter_m, camera)
            if detection.success and detection.center_xy and detection.radius_px
            else None
        )
        camera_point = pnp.sphere_center_camera_m.tolist() if pnp and pnp.success else None

        expected_distance_m = None
        if camera_point is not None:
            expected_distance_m = float(np.linalg.norm(np.asarray(camera_point, dtype=float)))

        profile_cfg = sonar_cfg["profile"]
        peaks = detect_profile_peaks(
            measurement.profile_data,
            float(profile_cfg["sample_period_sec"]),
            float(profile_cfg["sound_speed_m_s"]),
            float(profile_cfg["min_peak_height"]),
            float(profile_cfg["min_peak_prominence"]),
        )
        peak_analysis = select_profile_peak(
            peaks,
            expected_distance_m=expected_distance_m,
            distance_tolerance_m=float(profile_cfg["peak_expected_distance_tolerance_m"]),
            max_bottom_ratio=float(profile_cfg["max_bottom_ratio"]),
        )
        selected_peak = peak_analysis.get("selected_peak")
        selected_peak_distance_m = None if selected_peak is None else float(selected_peak["distance_m"])

        accepted, reasons = evaluate_sample_quality(
            detection_success=detection.success,
            pnp_success=bool(pnp and pnp.success),
            camera_point_m=None if camera_point is None else np.asarray(camera_point, dtype=float),
            sonar_distance_m=measurement.distance_m,
            sonar_confidence=measurement.confidence,
            sonar_confidence_threshold=float(sonar_cfg["confidence_threshold"]),
            sonar_min_range_m=float(sonar_cfg["range_m"]["min"]),
            sonar_max_range_m=float(sonar_cfg["range_m"]["max"]),
            selected_peak_distance_m=selected_peak_distance_m,
            peak_status=str(peak_analysis["status"]),
            config=calib_config["sample_filter"],
        )

        sample = {
            "sample_id": frame["frame_id"],
            "accepted": accepted,
            "reasons": reasons,
            "sync_dt_sec": dt,
            "frame": frame,
            "sonar": {
                "distance_m": measurement.distance_m,
                "confidence": measurement.confidence,
                "profile_size": len(measurement.profile_data),
            },
            "detection": asdict(detection),
            "pnp": None
            if pnp is None
            else {
                "success": pnp.success,
                "reprojection_error_px": pnp.reprojection_error_px,
                "reason": pnp.reason,
            },
            "camera_sphere_center_m": camera_point,
            "sonar_peak_analysis": peak_analysis,
        }

        output_jsonl = accepted_path if accepted else rejected_path
        append_jsonl(output_jsonl, sample)
        save_overlay(
            image_bgr,
            paths["overlays"] / f"{frame['frame_id']}.png",
            sample["detection"],
            accepted,
            reasons,
            frame["frame_id"],
        )
        if measurement.profile_data:
            save_profile_plot(measurement.profile_data, peak_analysis, paths["plots"] / f"profile_{frame['frame_id']}.png")

        all_samples.append(sample)
        LOGGER.info(
            "Processed %s (%d/%d): accepted=%s reasons=%s",
            frame["frame_id"],
            index + 1,
            len(frames),
            accepted,
            reasons or ["ok"],
        )

    summary = {
        "session_dir": str(session_dir),
        "num_frames": len(frames),
        "num_measurements": len(measurements),
        "accepted_count": sum(1 for sample in all_samples if sample["accepted"]),
        "rejected_count": sum(1 for sample in all_samples if not sample["accepted"]),
    }
    save_acceptance_plot(all_samples, paths["plots"] / "accepted_vs_rejected.png")
    write_json(summary_path, summary)
    return summary
