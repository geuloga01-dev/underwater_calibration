from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SonarMeasurement:
    timestamp_sec: float
    distance_m: float | None
    confidence: float | None
    profile_data: list[float] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PeakCandidate:
    index: int
    distance_m: float
    value: float
    prominence: float
    score: float
