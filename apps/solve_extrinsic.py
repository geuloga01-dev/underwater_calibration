from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.extrinsic_solver import solve_extrinsic
from src.calibration.visualization import save_residual_histogram
from src.utils.config import load_yaml
from src.utils.io import ensure_session_dirs, read_jsonl, write_yaml
from src.utils.logging_utils import get_logger


LOGGER = get_logger("solve_extrinsic")


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve camera-sonar extrinsic from accepted samples.")
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument("--sonar-config", required=True, type=Path)
    parser.add_argument("--calib-config", required=True, type=Path)
    args = parser.parse_args()

    paths = ensure_session_dirs(args.session_dir)
    samples = read_jsonl(paths["metadata"] / "accepted_samples.jsonl")
    sonar_config = load_yaml(args.sonar_config)
    calib_config = load_yaml(args.calib_config)["calibration"]

    result = solve_extrinsic(samples, sonar_config["sonar"], calib_config)
    payload = {
        "result": asdict(result),
        "session_dir": str(args.session_dir),
        "num_rejected_samples": len(read_jsonl(paths["metadata"] / "rejected_samples.jsonl")),
        "sonar_config_snapshot": sonar_config["sonar"],
        "calibration_config_snapshot": calib_config,
    }
    write_yaml(paths["metadata"] / "extrinsic_result.yaml", payload)
    save_residual_histogram(result.residuals_m, paths["plots"] / "extrinsic_residual_histogram.png")
    LOGGER.info("Extrinsic solve complete: mean_abs_residual_m=%.4f", result.mean_abs_residual_m)


if __name__ == "__main__":
    main()
