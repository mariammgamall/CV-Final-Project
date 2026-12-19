# Raw Development Video — Geometry and Pipeline Validation

## 1. Video specification

The raw CAM4 development clip is the intended input for the vehicle queue estimation experiment. The processed footage was previously used as the backdrop for synthetic regression demonstrations.

| Parameter | Raw development clip | Processed reference clip |
|---|---|---|
| Filename | `cam4_dev_001_raw.mp4` | `cam4_dev_001.mp4` |
| Resolution (width × height) | 640 × 480 px | 912 × 404 px |
| Frame rate | Approximately 10 FPS | 10 FPS |
| Frame count | 430 | 430 |
| Frame-index range | 0–429 | 0–429 |
| Duration | Approximately 43 s | 43 s |
| ROI configuration | `configs/roi_config_raw.json` | `configs/roi_config.json` |
| Experimental role | Development input | Historical synthetic regression reference |

SHA-256 of the verified raw video:

```text
478fc0110dd90b2476749e213bf54f2f2feaac473216c26ac0bc39bb34592d67
```

All spatial annotations and tracking observations used for the raw experiment must be expressed in the original 640 × 480 pixel coordinate system. The two video versions have different image geometry; coordinates from the processed reference must not be reused or converted by simple width/height scaling.

## 2. ROI geometry

The raw configuration in `configs/roi_config_raw.json` defines the counting polygon, stop line, and upstream-to-downstream lane direction.

| Parameter | Verified configuration value |
|---|---|
| Counting polygon vertices (x, y) | (258, 250), (418, 236), (427, 260), (267, 278) |
| Stop-line endpoints (x, y) | (257, 252), (265, 278) |
| Lane-direction endpoints (x, y) | (418, 252) → (286, 263) |
| Lane-direction unit vector (dx, dy) | (−0.996546, 0.083045) |
| Counting anchor | Bounding-box center |
| Coordinate origin | Upper-left corner of the original frame |

The stored unit vector agrees with the normalized displacement between the two direction endpoints. The configuration passes the existing ROI geometry validator.

![Raw ROI visual inspection at six frame indices](roi_review_raw_6frames.png)

**Figure 1.** Raw footage inspected at frame indices 0, 120, 150, 180, 300, and 429. Yellow indicates the counting polygon, red indicates the approximate stop line, and cyan indicates the lane direction, with a dot marking the downstream endpoint. The geometry is provisionally validated; the final lane boundaries and upstream counting extent require agreement with the manual annotation protocol.

The reported queue count represents stopped vehicles whose bounding-box centers fall inside this region. It does not necessarily represent the entire physical queue beyond the selected upstream boundary.

## 3. Pipeline compatibility verification

| Verification | Result |
|---|---|
| Raw video metadata and ROI frame dimensions | Consistent (640 × 480 px) |
| Raw ROI geometry validation | Passed |
| Existing regression suite | 17/17 tests passed using the original regression fixtures |
| Additional raw-geometry regression suite | 5/5 tests passed; total 22/22 |
| Synthetic tracking, two-frame classification and queue counting with raw geometry | Executed successfully |
| Visualization using raw footage and synthetic tracks | Successfully generated a 640 × 480, 200-frame demonstration |

The ROI tool, shared validation functions, two-frame classifier and visualizer support the new geometry without source-code changes. The raw synthetic demonstration is a functional compatibility test only. Existing synthetic trajectories use fixed pixel distances; the continuously creeping synthetic vehicle does not enter the new ROI during the 200-frame fixture. Consequently, synthetic queue-count metrics from the raw geometry are not suitable evidence of real-world accuracy or an optimal motion threshold.

The original synthetic fixtures and processed configuration remain separate regression references. A dedicated raw-geometry synthetic experiment would require trajectories designed to include the relevant stopped, moving and creeping cases inside the raw ROI.

## 4. Real-data integration and evaluation

The real experiment requires YOLO/ByteTrack observations generated from the exact raw development clip and manually annotated ground truth aligned to the same frames. The tracking table follows the shared schema:

```text
clip_id,frame_idx,track_id,x,y,w,h
```

Here, `x` and `y` are bounding-box center coordinates in original-image pixels; `w` and `h` describe box dimensions in pixels. Frame indices are zero-based and clip-local. All motion-classification methods operate on the shared observations and the same ROI configuration.

The following commands illustrate the two-frame baseline and visualization using the proposed clip ID `cam4_dev_001_raw`. The actual clip ID must match the dataset manifest and tracking table.

```powershell
python src/two_frame_baseline.py --tracks results/tracks.csv --roi configs/roi_config_raw.json --clip-id cam4_dev_001_raw --frame-count 430 --threshold 1.0 --out results/predictions_two_frame.csv
python src/visualizer.py --video data/cam4_dev_001_raw.mp4 --tracks results/tracks.csv --states results/predictions_two_frame.csv --roi configs/roi_config_raw.json --clip-id cam4_dev_001_raw --method two_frame --out results/queue_demo.mp4
```

The initial two-frame threshold is **1.0 px/frame** for development testing. Because image geometry has changed, the pixel-based motion thresholds for all methods must be calibrated using the raw development annotations. The selected parameters must remain fixed during held-out testing. The number of frames and temporal units must match the actual clip and sampling policy.

## 5. Verification limitations

The compatibility checks establish that the existing pipeline can accept the raw video geometry. Real tracking accuracy, ground-truth agreement, queue-count MAE and stop-confirmation delay remain unverified until the shared raw tracking observations and aligned manual annotations are available. Final evaluation must distinguish genuine raw footage results from synthetic regression outputs.
