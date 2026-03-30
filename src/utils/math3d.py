from __future__ import annotations

import math

import numpy as np


def radians(value_deg: float) -> float:
    return math.radians(value_deg)


def degrees(value_rad: float) -> float:
    return math.degrees(value_rad)


def direction_from_yaw_pitch(yaw_rad: float, pitch_rad: float) -> np.ndarray:
    direction = np.array(
        [
            math.cos(pitch_rad) * math.cos(yaw_rad),
            math.cos(pitch_rad) * math.sin(yaw_rad),
            math.sin(pitch_rad),
        ],
        dtype=float,
    )
    return direction / np.linalg.norm(direction)
