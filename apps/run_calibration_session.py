from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.pipeline import run_session_pipeline
from src.utils.config import load_camera_model, load_yaml
from src.utils.logging_utils import get_logger


LOGGER = get_logger("run_calibration_session")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one offline camera-sonar calibration session.")
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument("--camera-config", required=True, type=Path)
    parser.add_argument("--sonar-config", required=True, type=Path)
    parser.add_argument("--calib-config", required=True, type=Path)
    args = parser.parse_args()

    camera = load_camera_model(args.camera_config)
    sonar_config = load_yaml(args.sonar_config)
    calib_config = load_yaml(args.calib_config)["calibration"]
    summary = run_session_pipeline(args.session_dir, camera, sonar_config, calib_config)
    LOGGER.info("Session summary: %s", summary)


if __name__ == "__main__":
    main()
