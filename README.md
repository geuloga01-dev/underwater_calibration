# Underwater Camera-Sonar Calibration MVP

Python-first MVP for sphere-based camera-sonar extrinsic calibration in shallow underwater conditions. The design is inspired by the ESCalibr workflow and the IROS 2020 sphere-based idea, but restructured for offline/standalone Python execution, explicit debug artifacts, and reuse with Blue Robotics ExploreHD + Ping Sonar R2.

## 0. Runtime Dependencies

Install the core Python packages in your Ubuntu 22.04 / Python 3.10 environment:

```bash
pip install -r requirements.txt
```

## 1. Design Overview

This project separates the workflow into two stages:

1. Estimation stage
   - Load a single calibration session.
   - Match image frames and sonar measurements by timestamp.
   - Detect a dark sphere in the image.
   - Recover the sphere center in the camera frame with PnP from the known sphere diameter.
   - Analyze both reported sonar distance and profile-data peaks.
   - Accept or reject each sample with explicit reasons.
2. Validation stage
   - Solve sonar extrinsics using accepted samples only.
   - Save residuals, plots, overlays, and YAML results for later reuse.

### Core answers to the practical questions

1. How do we decide whether Ping really saw the sphere?
   - We do not trust `distance` alone.
   - We compare `reported_distance`, `profile_data` peak candidates, and the camera-based depth prior.
   - A sample is accepted only when the sphere is detected, sonar confidence is high enough, range is valid, and the selected peak is consistent with the camera-derived prior within tolerance.
2. What if the bottom reflection is stronger?
   - The peak analyzer extracts multiple peaks, scores them, and marks suspicious cases where the strongest peak is too far from the expected shallow range.
   - Such samples are rejected, but raw profile data is still stored for inspection.
3. How do we solve extrinsics from accepted samples?
   - We optimize sonar position and direction in the camera frame.
   - The loss penalizes mismatch between sonar measured range and geometric distance from the estimated sonar origin to the camera-reconstructed sphere center.
   - A beam-angle penalty discourages solutions where samples lie outside the sonar cone.
4. How do we reuse the result?
   - The final YAML stores translation, yaw/pitch, direction vector, residual summary, and config snapshot.
   - That YAML can be loaded later as a fixed camera-to-sonar transform for runtime use.

## 2. File Structure

```text
project/
  configs/
    camera.yaml
    sonar.yaml
    calibration.yaml
  apps/
    run_calibration_session.py
    analyze_profile_peaks.py
    solve_extrinsic.py
  src/
    camera/
      __init__.py
      intrinsics.py
    sonar/
      __init__.py
      models.py
      peak_analysis.py
    detection/
      __init__.py
      sphere_detector.py
    calibration/
      __init__.py
      extrinsic_solver.py
      pipeline.py
      pnp.py
      sample_filter.py
      visualization.py
    utils/
      __init__.py
      config.py
      io.py
      logging_utils.py
      math3d.py
  data/
    calibration_sessions/
      <session_id>/
        images/
        sonar/
        overlays/
        plots/
        metadata/
```

## 3. Expected Session Layout

Offline MVP assumes one session directory:

```text
data/calibration_sessions/<session_id>/
  images/
    frame_000001.png
    frame_000002.png
  metadata/
    frames.csv
  sonar/
    measurements.jsonl
```

### `frames.csv`

Required columns:

- `frame_id`
- `timestamp_sec`
- `image_path`

### `measurements.jsonl`

One JSON object per line:

```json
{
  "timestamp_sec": 1710000000.123,
  "distance_m": 0.84,
  "confidence": 92,
  "profile_data": [2, 3, 8, 20, 40, 18, 7]
}
```

Optional fields such as `temperature`, `gain_setting`, `note`, or raw Ping payloads may also be included and will be preserved.

## 4. Config Examples

See:

- [configs/camera.yaml](/C:/dev/underwater_calibration/configs/camera.yaml)
- [configs/sonar.yaml](/C:/dev/underwater_calibration/configs/sonar.yaml)
- [configs/calibration.yaml](/C:/dev/underwater_calibration/configs/calibration.yaml)

## 5. MVP Workflow

### Step A: Run one calibration session

```bash
python apps/run_calibration_session.py ^
  --session-dir data/calibration_sessions/example_pool_session ^
  --camera-config configs/camera.yaml ^
  --sonar-config configs/sonar.yaml ^
  --calib-config configs/calibration.yaml
```

What it does:

- loads image and sonar logs
- pairs them by timestamp
- detects the sphere
- estimates sphere 3D in the camera frame
- analyzes sonar profile peaks
- accepts or rejects each sample
- saves overlays and sample summaries

Success criteria:

- at least 10-20 accepted samples distributed across distance and image positions
- overlay images clearly show the detected circle and acceptance text
- `metadata/accepted_samples.jsonl` and `metadata/rejected_samples.jsonl` are created

### Step B: Analyze profile peaks only

```bash
python apps/analyze_profile_peaks.py ^
  --session-dir data/calibration_sessions/example_pool_session ^
  --sonar-config configs/sonar.yaml
```

What it does:

- inspects raw profile data
- reports strongest and selected candidate peaks
- saves diagnostic plots

Success criteria:

- plots show a repeatable shallow-range candidate when the sphere is present
- obvious bottom-dominant traces are easy to spot

### Step C: Solve camera-sonar extrinsic

```bash
python apps/solve_extrinsic.py ^
  --session-dir data/calibration_sessions/example_pool_session ^
  --sonar-config configs/sonar.yaml ^
  --calib-config configs/calibration.yaml
```

What it does:

- loads accepted samples only
- optimizes sonar position plus yaw/pitch in the camera frame
- saves residual plots and `extrinsic_result.yaml`

Success criteria:

- solver converges without hitting parameter bounds
- mean range residual is stable and small relative to your working range
- residual histogram does not show a heavy long tail from outliers

## 6. Debugging Checklist

### Sphere detection

- If detections fail often, inspect `overlays/`.
- Tune `blur_kernel`, `adaptive_threshold_block_size`, `min_radius_px`, and `dark_mask_threshold`.
- If the sphere outline is weak underwater, use the contour fallback before trying a different detector.

### PnP reconstruction

- If PnP fails, verify camera intrinsics and distortion in [configs/camera.yaml](/C:/dev/underwater_calibration/configs/camera.yaml).
- Check whether detected radius is large enough for stable geometry.
- Confirm the configured sphere diameter matches the physical ball.

### Sonar peak selection

- If bottom reflections dominate, inspect `plots/profile_*.png`.
- Tighten `peak_expected_distance_tolerance_m` and `max_bottom_ratio`.
- In shallow pools, keep the expected distance prior narrow around 0.6-1.2 m.

### Extrinsic solver

- If the fit is unstable, collect more samples across lateral positions and depths.
- Avoid solving from samples that all lie on a very narrow line of sight.
- If needed, start with a hand-measured initialization in the config.

## 7. TODO After MVP

- Add live acquisition mode for USB camera + Ping serial in the same package.
- Add ROS2 adapters for image and Ping topic input.
- Add robust loss scheduling and automatic outlier trimming.
- Add a richer sonar target model using cone intersection, not just range plus beam penalty.
- Add calibration report generation as a single HTML summary.
- Add session browser utilities for comparing multiple pool runs.
