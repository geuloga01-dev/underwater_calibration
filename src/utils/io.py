from __future__ import annotations

import csv
import json
from bisect import bisect_left
from pathlib import Path
from typing import Any

from src.sonar.models import SonarMeasurement


def ensure_session_dirs(session_dir: Path) -> dict[str, Path]:
    paths = {
        "root": session_dir,
        "images": session_dir / "images",
        "sonar": session_dir / "sonar",
        "metadata": session_dir / "metadata",
        "overlays": session_dir / "overlays",
        "plots": session_dir / "plots",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def load_frames_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing frames csv: {path}")

    frames: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            frames.append(
                {
                    "frame_id": row["frame_id"],
                    "timestamp_sec": float(row["timestamp_sec"]),
                    "image_path": row["image_path"],
                }
            )
    return frames


def load_sonar_jsonl(path: Path) -> list[SonarMeasurement]:
    if not path.exists():
        raise FileNotFoundError(f"Missing sonar jsonl: {path}")

    measurements: list[SonarMeasurement] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            profile_data = payload.get("profile_data", []) or []
            extra = {key: value for key, value in payload.items() if key not in {"timestamp_sec", "distance_m", "confidence", "profile_data"}}
            measurements.append(
                SonarMeasurement(
                    timestamp_sec=float(payload["timestamp_sec"]),
                    distance_m=None if payload.get("distance_m") is None else float(payload["distance_m"]),
                    confidence=None if payload.get("confidence") is None else float(payload["confidence"]),
                    profile_data=[float(value) for value in profile_data],
                    extra=extra,
                )
            )
    measurements.sort(key=lambda item: item.timestamp_sec)
    return measurements


def find_nearest_measurement(
    timestamp_sec: float, measurements: list[SonarMeasurement], max_time_delta_sec: float
) -> tuple[SonarMeasurement | None, float | None]:
    if not measurements:
        return None, None

    timestamps = [measurement.timestamp_sec for measurement in measurements]
    position = bisect_left(timestamps, timestamp_sec)
    candidates: list[SonarMeasurement] = []
    if position < len(measurements):
        candidates.append(measurements[position])
    if position > 0:
        candidates.append(measurements[position - 1])
    if not candidates:
        return None, None

    best = min(candidates, key=lambda item: abs(item.timestamp_sec - timestamp_sec))
    dt = abs(best.timestamp_sec - timestamp_sec)
    if dt > max_time_delta_sec:
        return None, dt
    return best, dt


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def reset_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)
