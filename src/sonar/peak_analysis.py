from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from .models import PeakCandidate


def profile_bin_distance_m(sample_period_sec: float, sound_speed_m_s: float) -> float:
    return sample_period_sec * sound_speed_m_s / 2.0


def profile_index_to_distance_m(index: int, sample_period_sec: float, sound_speed_m_s: float) -> float:
    return index * profile_bin_distance_m(sample_period_sec, sound_speed_m_s)


def _peak_prominence(values: np.ndarray, index: int) -> float:
    left = values[index - 1] if index > 0 else values[index]
    right = values[index + 1] if index + 1 < len(values) else values[index]
    return float(values[index] - max(left, right))


def detect_profile_peaks(
    profile_data: list[float],
    sample_period_sec: float,
    sound_speed_m_s: float,
    min_peak_height: float,
    min_peak_prominence: float,
) -> list[PeakCandidate]:
    if not profile_data:
        return []

    values = np.asarray(profile_data, dtype=float)
    if values.size < 3:
        return []

    peaks: list[PeakCandidate] = []
    for index in range(1, len(values) - 1):
        if values[index] < min_peak_height:
            continue
        if not (values[index] >= values[index - 1] and values[index] >= values[index + 1]):
            continue
        prominence = _peak_prominence(values, index)
        if prominence < min_peak_prominence:
            continue
        peaks.append(
            PeakCandidate(
                index=index,
                distance_m=profile_index_to_distance_m(index, sample_period_sec, sound_speed_m_s),
                value=float(values[index]),
                prominence=prominence,
                score=float(values[index] + prominence),
            )
        )

    peaks.sort(key=lambda item: item.score, reverse=True)
    return peaks


def select_profile_peak(
    peaks: list[PeakCandidate],
    expected_distance_m: float | None,
    distance_tolerance_m: float,
    max_bottom_ratio: float,
) -> dict[str, Any]:
    if not peaks:
        return {"selected_peak": None, "status": "no_peaks", "reason": "no_profile_peak"}

    strongest = peaks[0]
    selected = strongest
    reason = "strongest_peak"
    status = "ok"

    close_candidates: list[PeakCandidate] = []
    if expected_distance_m is not None:
        close_candidates = [peak for peak in peaks if abs(peak.distance_m - expected_distance_m) <= distance_tolerance_m]
        if close_candidates:
            selected = close_candidates[0]
            reason = "expected_range_match"
        else:
            status = "suspicious"
            reason = "no_peak_near_expected_range"

    if expected_distance_m is not None and strongest.distance_m > expected_distance_m + distance_tolerance_m:
        if close_candidates and strongest.value > close_candidates[0].value * max_bottom_ratio:
            status = "bottom_dominant"
            reason = "bottom_like_peak_is_too_strong"

    return {
        "selected_peak": asdict(selected),
        "strongest_peak": asdict(strongest),
        "status": status,
        "reason": reason,
        "all_peaks": [asdict(peak) for peak in peaks],
    }
