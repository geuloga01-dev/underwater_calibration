from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.camera.intrinsics import CameraModel


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_camera_model(path: str | Path) -> CameraModel:
    data = load_yaml(path)
    camera_data = data.get("camera")
    if not camera_data:
        raise ValueError(f"Camera config missing 'camera' section: {path}")

    intrinsics = camera_data.get("intrinsics")
    distortion = camera_data.get("distortion", {}).get("coefficients")
    resolution = camera_data.get("resolution")
    if not intrinsics or not distortion or not resolution:
        raise ValueError(f"Camera intrinsics/distortion/resolution missing in {path}")

    camera_matrix = np.array(
        [
            [intrinsics["fx"], 0.0, intrinsics["cx"]],
            [0.0, intrinsics["fy"], intrinsics["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    distortion_array = np.array(distortion, dtype=np.float32).reshape(-1, 1)
    return CameraModel(
        name=str(camera_data.get("name", "camera")),
        width=int(resolution["width"]),
        height=int(resolution["height"]),
        camera_matrix=camera_matrix,
        distortion=distortion_array,
    )
