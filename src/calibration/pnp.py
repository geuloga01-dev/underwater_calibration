from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.camera.intrinsics import CameraModel


@dataclass
class PnPResult:
    success: bool
    sphere_center_camera_m: np.ndarray | None
    sphere_radius_camera_m: float | None
    rvec: np.ndarray | None
    tvec: np.ndarray | None
    reprojection_error_px: float | None
    reason: str | None


def estimate_sphere_center_from_circle(
    center_xy: tuple[float, float],
    radius_px: float,
    sphere_diameter_m: float,
    camera: CameraModel,
) -> PnPResult:
    radius_m = sphere_diameter_m / 2.0
    object_points = np.array(
        [
            [-radius_m, 0.0, 0.0],
            [radius_m, 0.0, 0.0],
            [0.0, -radius_m, 0.0],
            [0.0, radius_m, 0.0],
        ],
        dtype=np.float32,
    )
    cx, cy = center_xy
    image_points = np.array(
        [
            [cx - radius_px, cy],
            [cx + radius_px, cy],
            [cx, cy - radius_px],
            [cx, cy + radius_px],
        ],
        dtype=np.float32,
    )

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera.camera_matrix,
        camera.distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return PnPResult(False, None, None, None, None, None, "solvepnp_failed")

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera.camera_matrix, camera.distortion)
    projected = projected.reshape(-1, 2)
    reprojection_error = float(np.linalg.norm(projected - image_points, axis=1).mean())

    center_camera = tvec.reshape(3).astype(float)
    return PnPResult(
        success=True,
        sphere_center_camera_m=center_camera,
        sphere_radius_camera_m=radius_m,
        rvec=rvec,
        tvec=tvec,
        reprojection_error_px=reprojection_error,
        reason=None,
    )
