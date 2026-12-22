# Dataset Information

## Dataset Source

- **Dataset:** NGSIM Lankershim Boulevard Videos
- **Provider:** U.S. Department of Transportation / Federal Highway Administration
- **Official source:** [NGSIM Lankershim Boulevard Videos](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Program-Lankershi/uv3e-y54k)
- **Camera:** Camera 4
- **Recording periods:** 08:30–08:45 a.m. and 08:45–09:00 a.m.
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

## Test Clip

- **Source video:** `lankershim-camera4-0845am-0900am.avi`
- **File:** `cam4_test_001_raw.mp4`
- **Clip ID:** `cam4_test_001_raw`
- **Time range:** `04:50–05:50`
- **Duration:** 60 seconds
- **Resolution:** 640 × 480 pixels
- **Frame rate:** 10 FPS
- **Total frames:** 600 (0–599)
- **ROI configuration:** `configs/roi_config_raw.json`

The test clip was extracted from a separate recording
of the same camera. It contains multiple vehicles
queuing, stopping and resuming movement.

It is reserved for final evaluation after all method
parameters have been fixed using the development clip.

## Region of Interest (ROI)

A single approach lane is selected, with vehicles moving
from right to left toward the stop line.

The processed clip has a separate ROI configuration due
to differences in resolution and image geometry.

The raw development and test clips share the same
ROI configuration and coordinate system.

All three methods must use the same tracking data,
ROI configuration and coordinate system for each clip
to ensure a fair comparison.

## Ground Truth Annotation

- `ground_truth.csv` records the number of stopped vehicles
  inside the selected lane every 10 frames.
- `stop_events.csv` records individual vehicle stop and
  movement resumption frames.
- Each clip is identified using its unique `clip_id`.
- All frame indices are zero-based.
- All timestamps are relative to the beginning of each clip.
- Stop and resume events are annotated at individual-frame
  resolution.

### Annotation Schedule

| Clip ID | Total Frames | Sampling Interval | Required Annotations |
|---|---:|---:|---:|
| `cam4_dev_001_raw` | 430 | 10 frames | 43 |
| `cam4_test_001_raw` | 600 | 10 frames | 60 |

## Evaluation

The raw development clip is used for implementation,
parameter tuning and preliminary evaluation.

The separate raw test clip is reserved for final
evaluation of the three vehicle motion classification
methods using the same tracking data, ROI and ground
truth annotations.

No parameter tuning is performed on the test clip.
## Evaluation Protocol Update

The original test clip was initially reserved for
independent evaluation.

During test inspection, duplicate detections caused by
overlapping tile boundaries were identified and corrected.

Consequently, cam4_test_001_raw is now classified as a
reviewed test clip for diagnostic and post-review evaluation.

The original evaluation is retained for comparison.

Future method development may use the reviewed clip
for error analysis, but independent performance claims
must be based on fresh holdout data.

All final method parameters must be frozen before
evaluating the fresh holdout.

See:
- tile_review.md
- docs/track_id_remapping.md
- docs/post_review_evaluation.md

## Expanded Dataset and Video Access

Raw videos:
https://drive.google.com/drive/folders/1Ilak9T-5hqSf00uD78pVRBcQJPPQJCuz

All clips use NGSIM Lankershim Camera 4,
640x480 resolution and approximately 10 FPS.

| Clip | Frames | Role |
|---|---:|---|
| cam4_dev_001_raw.mp4 | 430 | Development |
| cam4_dev_002_raw.mp4 | 600 | Development |
| cam4_dev_003_raw.mp4 | 600 | Development |
| cam4_test_001_raw.mp4 | 600 | Reviewed diagnostic test |
| cam4_holdout_001_raw.mp4 | 600 | Independent holdout |
| cam4_holdout_002_raw.mp4 | 600 | Independent holdout |

Total: 3430 frames across six non-overlapping clips.

### Expanded Clip Extraction

Times are relative to the original source video.

| Clip | Source recording | Interval (seconds) |
|---|---|---|
| dev_002 | 08:30-08:45 | 180-240 |
| dev_003 | 08:30-08:45 | 810-870 |
| holdout_001 | 08:45-09:00 | 150-210 |
| holdout_002 | 08:45-09:00 | 480-540 |

### Visualization Outputs

Final reviewed-test comparisons:
https://drive.google.com/drive/folders/1h3vZR0p4Wmj5xH_5YW6fvCvsJYqCgnRx

Historical tracking outputs:
https://drive.google.com/drive/folders/187nPiTZGLRgXqD_E41WNU_c-BqQwQrCP

Historical tracking videos are retained for documentation
and are not additional raw evaluation clips.

The hybrid parameters were frozen using development data
before independent holdout evaluation.


## Expanded Dataset and Video Access

Raw videos:
https://drive.google.com/drive/folders/1Ilak9T-5hqSf00uD78pVRBcQJPPQJCuz

All clips use NGSIM Lankershim Camera 4,
640x480 resolution and approximately 10 FPS.

| Clip | Frames | Role |
|---|---:|---|
| cam4_dev_001_raw.mp4 | 430 | Development |
| cam4_dev_002_raw.mp4 | 600 | Development |
| cam4_dev_003_raw.mp4 | 600 | Development |
| cam4_test_001_raw.mp4 | 600 | Reviewed diagnostic test |
| cam4_holdout_001_raw.mp4 | 600 | Independent holdout |
| cam4_holdout_002_raw.mp4 | 600 | Independent holdout |

Total: 3430 frames across six non-overlapping clips.

### Expanded Clip Extraction

Times are relative to the original source video.

| Clip | Source recording | Interval (seconds) |
|---|---|---|
| dev_002 | 08:30-08:45 | 180-240 |
| dev_003 | 08:30-08:45 | 810-870 |
| holdout_001 | 08:45-09:00 | 150-210 |
| holdout_002 | 08:45-09:00 | 480-540 |

### Visualization Outputs

Final reviewed-test comparisons:
https://drive.google.com/drive/folders/1h3vZR0p4Wmj5xH_5YW6fvCvsJYqCgnRx

Historical tracking outputs:
https://drive.google.com/drive/folders/187nPiTZGLRgXqD_E41WNU_c-BqQwQrCP

Historical tracking videos are retained for documentation
and are not additional raw evaluation clips.

The hybrid parameters were frozen using development data
before independent holdout evaluation.

