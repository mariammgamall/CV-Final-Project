# Dataset Information

## Dataset Source

- **Dataset:** NGSIM Lankershim Boulevard Videos
- **Provider:** U.S. Department of Transportation / Federal Highway Administration
- **Official source:** [NGSIM Lankershim Boulevard Videos](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Program-Lankershi/uv3e-y54k)
- **Camera and recording period:** Camera 4, 08:30–08:45 a.m.
- **Drive folder:** [CV Dataset](https://drive.google.com/drive/folders/1jxiqdeTTQYXilKHFHNbDx-9KuJg9c1i0?usp=sharing)

## Development Clips

Two versions of the same traffic scene are available for
different stages of the project.

### 1. Processed Clip — Preliminary Setup

- **Source video:** `lankershim-camera4-0830am-0845am-processed.avi`
- **File:** `cam4_dev_001.mp4`
- **Clip ID:** `cam4_dev_001`
- **Time range:** `00:12–00:55`
- **Duration:** 43 seconds
- **Resolution:** 912 × 404 pixels
- **Frame rate:** 10 FPS
- **ROI configuration:** `configs/roi_config.json`

This version contains visible vehicle IDs and bounding boxes.
It was used for initial scene inspection and ROI setup and
is retained as a reference.

### 2. Raw Clip — Primary Development Data

- **Source video:** `lankershim-camera4-0830am-0845am.avi`
- **File:** `cam4_dev_001_raw.mp4`
- **Clip ID:** `cam4_dev_001_raw`
- **Time range:** `00:12–00:55`
- **Duration:** 43 seconds
- **Resolution:** 640 × 480 pixels
- **Frame rate:** 10 FPS
- **Total frames:** 430 (0–429)
- **ROI configuration:** `configs/roi_config_raw.json`

The raw footage was selected to avoid interference from
existing vehicle IDs and bounding box overlays during
vehicle detection and tracking.

It is used for manual ground truth annotation, detection,
tracking, method development and parameter tuning.

## Region of Interest (ROI)

A single approach lane is selected, with vehicles moving
from right to left toward the stop line.

Each video version has a separate ROI configuration due
to differences in resolution and image geometry.

All methods must use the same raw clip, ROI configuration
and coordinate system for a fair comparison.

## Ground Truth Annotation

- `ground_truth.csv` records the number of stopped vehicles
  inside the selected lane every 10 frames.
- `stop_events.csv` records individual vehicle stop and
  movement resumption frames.
- All frame indices are zero-based.
- All timestamps are relative to the beginning of the clip.

## Evaluation

The raw development clip is used for implementation,
parameter tuning and preliminary evaluation.

A separate raw clip will be selected for final evaluation
to assess the performance of the three methods on unseen data.