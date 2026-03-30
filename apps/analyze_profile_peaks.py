from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.visualization import save_profile_plot
from src.sonar.peak_analysis import detect_profile_peaks, select_profile_peak
from src.utils.config import load_yaml
from src.utils.io import ensure_session_dirs, load_sonar_jsonl, write_json
from src.utils.logging_utils import get_logger


LOGGER = get_logger("analyze_profile_peaks")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze raw Ping profile peaks for one session.")
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument("--sonar-config", required=True, type=Path)
    args = parser.parse_args()

    sonar_config = load_yaml(args.sonar_config)["sonar"]
    profile_cfg = sonar_config["profile"]
    paths = ensure_session_dirs(args.session_dir)
    measurements = load_sonar_jsonl(paths["sonar"] / "measurements.jsonl")

    summary = {"num_measurements": len(measurements), "entries": []}
    for index, measurement in enumerate(measurements):
        peaks = detect_profile_peaks(
            measurement.profile_data,
            float(profile_cfg["sample_period_sec"]),
            float(profile_cfg["sound_speed_m_s"]),
            float(profile_cfg["min_peak_height"]),
            float(profile_cfg["min_peak_prominence"]),
        )
        analysis = select_profile_peak(
            peaks,
            expected_distance_m=measurement.distance_m,
            distance_tolerance_m=float(profile_cfg["peak_expected_distance_tolerance_m"]),
            max_bottom_ratio=float(profile_cfg["max_bottom_ratio"]),
        )
        summary["entries"].append(
            {
                "index": index,
                "timestamp_sec": measurement.timestamp_sec,
                "distance_m": measurement.distance_m,
                "confidence": measurement.confidence,
                "analysis": analysis,
            }
        )
        if measurement.profile_data:
            save_profile_plot(measurement.profile_data, analysis, paths["plots"] / f"profile_only_{index:06d}.png")

    write_json(paths["metadata"] / "profile_peak_summary.json", summary)
    LOGGER.info("Analyzed %d sonar profile entries", len(measurements))


if __name__ == "__main__":
    main()
