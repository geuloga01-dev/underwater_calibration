from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np


def save_overlay(
    image_bgr: np.ndarray,
    output_path: Path,
    detection: dict[str, Any],
    accepted: bool,
    reasons: list[str],
    sample_id: str,
) -> None:
    overlay = image_bgr.copy()
    color = (0, 200, 0) if accepted else (0, 0, 255)
    if detection.get("success") and detection.get("center_xy") and detection.get("radius_px"):
        center = tuple(int(v) for v in detection["center_xy"])
        radius = int(detection["radius_px"])
        cv2.circle(overlay, center, radius, color, 2)
        cv2.circle(overlay, center, 4, (255, 255, 0), -1)

    cv2.putText(overlay, sample_id, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    status_text = "ACCEPTED" if accepted else "REJECTED"
    cv2.putText(overlay, status_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    reason_text = ", ".join(reasons) if reasons else "ok"
    cv2.putText(overlay, reason_text[:120], (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)


def save_acceptance_plot(samples: list[dict[str, Any]], output_path: Path) -> None:
    accepted = [sample for sample in samples if sample["accepted"]]
    rejected = [sample for sample in samples if not sample["accepted"]]

    plt.figure(figsize=(8, 5))
    if accepted:
        plt.scatter(
            [s["camera_sphere_center_m"][0] for s in accepted],
            [s["camera_sphere_center_m"][2] for s in accepted],
            label="accepted",
            c="green",
        )
    if rejected:
        points = [s["camera_sphere_center_m"] for s in rejected if s["camera_sphere_center_m"] is not None]
        if points:
            plt.scatter([p[0] for p in points], [p[2] for p in points], label="rejected", c="red")
    plt.xlabel("camera x [m]")
    plt.ylabel("camera z [m]")
    plt.title("Accepted vs rejected samples")
    plt.legend()
    plt.grid(True, alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_profile_plot(profile_data: list[float], peak_analysis: dict[str, Any], output_path: Path) -> None:
    values = np.asarray(profile_data, dtype=float)
    plt.figure(figsize=(9, 4))
    plt.plot(values, label="profile")
    for peak in peak_analysis.get("all_peaks", []):
        plt.axvline(peak["index"], color="orange", alpha=0.3)
    selected = peak_analysis.get("selected_peak")
    if selected is not None:
        plt.scatter([selected["index"]], [selected["value"]], c="green", label="selected")
    strongest = peak_analysis.get("strongest_peak")
    if strongest is not None:
        plt.scatter([strongest["index"]], [strongest["value"]], c="red", label="strongest")
    plt.title(f"Profile peak analysis: {peak_analysis.get('status', 'unknown')}")
    plt.xlabel("bin")
    plt.ylabel("intensity")
    plt.legend()
    plt.grid(True, alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_residual_histogram(residuals_m: list[float], output_path: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.hist(residuals_m, bins=20, color="steelblue", edgecolor="black")
    plt.xlabel("range residual [m]")
    plt.ylabel("count")
    plt.title("Extrinsic residual histogram")
    plt.grid(True, alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
