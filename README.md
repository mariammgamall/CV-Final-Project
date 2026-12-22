# Vision-Based Stopped Vehicle Queue Estimation Using Multi-Frame Motion Trends

**CSE429 - Computer Vision and Pattern Recognition**  
Egypt-Japan University of Science and Technology (E-JUST)  
Fall 2026

## Project Overview

This project investigates vision-based estimation of stopped vehicle queues at a traffic intersection using fixed-camera footage.

The objective is to count stationary vehicles within a predefined lane region of interest (ROI) and evaluate the ability of different motion classification methods to detect vehicle stopping and movement resumption.

The proposed hybrid method combines long-window and short-window motion trends to balance stable stop detection with responsive movement detection.

## Project Objectives

- Detect and track vehicles in fixed-camera traffic footage.
- Estimate stopped vehicle queues within a predefined lane ROI.
- Compare conventional and multi-frame motion classification methods.
- Investigate the trade-off between stable stop detection and responsive movement detection.
- Evaluate queue estimation accuracy and stop/resume event timing.
- Establish a foundation for future adaptive traffic signal control systems.

## System Pipeline

```mermaid
flowchart TD
    A[Raw Traffic Video] --> B[YOLO Vehicle Detection]
    B --> C[ByteTrack Vehicle Tracking]
    C --> D[Vehicle Center Trajectories]
    D --> E[Two-Frame Baseline]
    D --> F[State Machine]
    D --> G[Multi-Frame Trend]
    D --> H[Proposed Hybrid Method]
    E --> I[ROI-Based Queue Estimation]
    F --> I
    G --> I
    H --> I
    I --> J[Evaluation and Visualization]
    K[Manual Ground Truth] --> J
```

## Motion Classification Methods

| Method | Description |
|---|---|
| Two-Frame Baseline | Uses displacement between consecutive vehicle observations. |
| State Machine | Uses motion thresholds and temporal confirmation counters. |
| Multi-Frame Trend | Estimates motion using linear regression over recent vehicle positions. |
| Proposed Hybrid | Combines longer-window and shorter-window regression estimates for stop and resume decisions. |

All methods use shared vehicle tracking outputs and the same ROI to support a controlled comparison.

A zero-count baseline is also included in the evaluation to assess the effect of empty-queue samples on overall performance.

## Dataset

The experiments use six non-overlapping clips from NGSIM Lankershim Boulevard Camera 4.

- Resolution: 640 x 480 pixels
- Frame rate: approximately 10 FPS
- Total video frames: 3,430
- Total video duration: approximately 343 seconds
- Total sampled queue annotations: 343
- Queue annotation interval: 10 frames (approximately one second)
- Camera configuration: fixed camera
- Target: stopped vehicles within a predefined lane ROI

| Clip | Frames | Annotated Samples | Role |
|---|---:|---:|---|
| cam4_dev_001_raw | 430 | 43 | Development |
| cam4_dev_002_raw | 600 | 60 | Development |
| cam4_dev_003_raw | 600 | 60 | Development |
| cam4_test_001_raw | 600 | 60 | Reviewed diagnostic test |
| cam4_holdout_001_raw | 600 | 60 | Holdout |
| cam4_holdout_002_raw | 600 | 60 | Holdout |
| **Total** | **3,430** | **343** | |

### Data and Resources

- [Official NGSIM Dataset](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Program-Lankershi/uv3e-y54k)
- [Raw Video Clips](https://drive.google.com/drive/folders/1Ilak9T-5hqSf00uD78pVRBcQJPPQJCuz)
- [Visualization Videos](https://drive.google.com/drive/folders/1h3vZR0p4Wmj5xH_5YW6fvCvsJYqCgnRx)
- [Historical Outputs](https://drive.google.com/drive/folders/187nPiTZGLRgQd_E41WNU_c-BqQwQrCP)
- [Dataset Documentation](dataset_info.md)

## Detection and Tracking

Vehicle detection uses a third-party YOLO11m model fine-tuned on VisDrone.

ByteTrack associates detections across frames to generate vehicle trajectories.

Overlapping image tiles are used to improve the visibility of small vehicles. A tile-fragment filtering mechanism reduces duplicate detections near internal tile boundaries.

The detector was not trained by the project team.

### Detection and Tracking Outputs

Each vehicle observation contains:

- Clip identifier
- Frame index
- Vehicle track ID
- Horizontal center coordinate
- Vertical center coordinate
- Bounding-box width
- Bounding-box height

The shared tracking outputs are used as inputs to all motion classification methods.

Model source:

https://huggingface.co/dronefreak/visdrone-yolov11m

See [Model Weights Documentation](model_weights.md) for reproducibility details.

## Region of Interest and Queue Estimation

A manually defined polygon represents the target traffic lane near the stop line.

A vehicle contributes to the estimated stopped queue when:

1. Its bounding-box center lies inside the predefined ROI.
2. Its motion state is classified as stopped.

Moving vehicles and vehicles with unknown motion states are not included in the stopped queue count.

The same ROI is used across all methods and video clips.

Configuration: `configs/roi_config_raw.json`

## Proposed Hybrid Method

The proposed method estimates vehicle motion by fitting linear regressions to the horizontal and vertical center coordinates over recent observations.

The estimated motion magnitude is calculated as:

$$
v = \sqrt{v_x^2 + v_y^2}
$$

where:

- $v_x$ is the regression slope of horizontal vehicle positions.
- $v_y$ is the regression slope of vertical vehicle positions.
- $v$ is the estimated motion magnitude in pixels per frame.

Actual frame indices are used in the regression calculation.

A longer observation window supports stable stop detection, while a shorter window supports faster movement-resumption detection.

Temporal confirmation counters reduce unstable state changes.

### Hybrid Decision Logic

- Long-window and short-window motion estimates must both satisfy the stop threshold to provide stopping evidence.
- The short-window motion estimate is used to provide movement-resumption evidence.
- Consecutive supporting observations are required before changing the vehicle state.
- Intermediate motion values preserve the previous state while resetting confirmation counters.
- Large tracking gaps reset the motion history and classification state.

### Frozen Hybrid Parameters

| Parameter | Value |
|---|---:|
| Long window | 5 observations |
| Short window | 3 observations |
| Stop threshold | 0.75 px/frame |
| Move threshold | 1.0 px/frame |
| Stop confirmation | 3 observations |
| Move confirmation | 2 observations |
| Maximum allowed frame gap | 3 frames |

Parameters were selected using development data before holdout evaluation.

Configuration: `configs/hybrid_final.json`

### Research Contribution

The project investigates whether combining two temporal motion windows can improve the balance between stable stopped-vehicle classification and responsive movement-resumption detection.

The contribution is evaluated through a controlled comparison using shared vehicle trajectories, a common ROI, manual annotations, queue-count metrics, and event-timing metrics.

The project does not claim that multi-frame regression itself is a new technique or that the proposed hybrid method consistently outperforms all existing approaches.

## Ground Truth Annotation

Manual annotations are used to evaluate stopped vehicle counts and motion transition events.

Queue-count annotations include:

- Clip identifier
- Frame index
- Timestamp
- Number of stopped vehicles inside the ROI

Event annotations include:

- Manual vehicle identifier
- Stop frame index
- Resume frame index
- Associated tracking ID, when available

The annotation tool supports frame navigation, ROI visualization, queue-count labeling, and stop/resume event annotation.

Uncertain event-to-track associations are retained as unmatched rather than assigning unsupported tracking IDs.

## Evaluation Protocol

The evaluation includes:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Exact queue-count accuracy
- Non-empty queue performance
- Overestimated and underestimated frames
- Stop and resume event matching rates
- Event detection delays

### Queue Count Metrics

For manually annotated frames, let $q_i$ represent the ground-truth queue count and $\hat{q}_i$ represent the predicted queue count.

$$
MAE = \frac{1}{N}\sum_{i=1}^{N}|\hat{q}_i-q_i|
$$

$$
RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(\hat{q}_i-q_i)^2}
$$

Exact queue-count accuracy is the percentage of annotated frames for which the predicted count equals the manual count.

Non-empty queue metrics are calculated separately using only annotated frames with at least one stopped vehicle.

### Event Timing Evaluation

Stop and resume events are matched using a tolerance of 20 frames, corresponding to approximately two seconds.

Event detection delay is calculated as:

$$
Delay = \frac{f_{predicted}-f_{manual}}{FPS}
$$

- Negative delay indicates early detection.
- Positive delay indicates late detection.
- Zero delay indicates detection at the annotated frame.

Unmatched events are reported separately from timing errors.

Timing errors are calculated only for matched events and should be interpreted together with event matching rates.

### Dataset Separation

Development clips are used for method development and parameter selection.

The original test clip was used for diagnostic analysis of tracking errors and is therefore reported separately from the holdout clips.

The hybrid parameters were frozen before holdout evaluation.

## Experimental Results

### Development Results

163 annotated frames across three clips, including 28 non-empty queue samples.

| Method | MAE | RMSE | Accuracy |
|---|---:|---:|---:|
| Zero Baseline | 0.3313 | 0.8862 | 82.82% |
| Two-Frame | 0.0982 | 0.3503 | **91.41%** |
| State Machine | **0.0920** | **0.3034** | 90.80% |
| Multi-Frame | 0.0982 | 0.3133 | 90.18% |
| Hybrid | 0.0982 | 0.3133 | 90.18% |

#### Non-Empty Queue Performance

| Method | MAE | RMSE | Accuracy |
|---|---:|---:|---:|
| Zero Baseline | 1.9286 | 2.1381 | 0.00% |
| Two-Frame | 0.5357 | 0.8238 | 53.57% |
| State Machine | **0.4286** | **0.6547** | **57.14%** |
| Multi-Frame | 0.4643 | 0.6814 | 53.57% |
| Hybrid | 0.4643 | 0.6814 | 53.57% |

The state-machine method achieved the lowest development MAE and RMSE.

The hybrid method achieved approximately 10.6% lower overall RMSE and 13.3% lower non-empty queue MAE compared with the two-frame baseline.

The hybrid and multi-frame methods achieved identical aggregate queue-count metrics on the development dataset.

![Development MAE](results/final_dev/summary/mae.png)

![Development RMSE](results/final_dev/summary/rmse.png)

![Development Accuracy](results/final_dev/summary/accuracy.png)

![Development Non-Empty Queue MAE](results/final_dev/summary/non_empty_mae.png)

### Reviewed Diagnostic Test

60 annotated frames, including 31 non-empty queue samples.

| Method | MAE | RMSE | Accuracy |
|---|---:|---:|---:|
| Zero Baseline | 1.6500 | 2.3910 | 48.33% |
| Two-Frame | 0.4667 | 0.8367 | 63.33% |
| State Machine | 0.4167 | 0.8266 | 68.33% |
| Multi-Frame | 0.4000 | 0.7958 | 68.33% |
| Hybrid | **0.3500** | **0.6952** | **70.00%** |

#### Non-Empty Queue Performance

| Method | MAE | RMSE | Accuracy |
|---|---:|---:|---:|
| Zero Baseline | 3.1935 | 3.3263 | 0.00% |
| Two-Frame | 0.6452 | 0.8799 | 41.94% |
| State Machine | 0.5161 | 0.7620 | 51.61% |
| Multi-Frame | **0.4839** | **0.6956** | **51.61%** |
| Hybrid | **0.4839** | **0.6956** | **51.61%** |

#### Stop and Resume Event Matching

| Method | Stop Events Matched | Resume Events Matched | Mean Resume Delay |
|---|---:|---:|---:|
| Two-Frame | **4/5** | **5/5** | -0.34 s |
| State Machine | 1/5 | 1/5 | +1.80 s |
| Multi-Frame | 2/5 | 0/5 | N/A |
| Hybrid | 3/5 | 3/5 | +1.70 s |

#### Key Findings

- The hybrid method reduced MAE by 25% compared with the two-frame baseline.
- The hybrid method reduced MAE by 12.5% compared with the multi-frame method.
- The hybrid method achieved the highest overall exact queue-count accuracy.
- The hybrid method matched three of five resume events, compared with zero of five for the multi-frame method.
- The two-frame baseline achieved the highest event matching rates.
- The hybrid and multi-frame methods achieved identical non-empty queue metrics.

These results represent diagnostic performance rather than independent validation.

![Reviewed Test Comparison](docs/test_queue_comparison.png)

### Preliminary Holdout Results

120 sampled frames across two additional clips, including 15 preliminary non-empty queue samples.

| Method | MAE | RMSE | Accuracy |
|---|---:|---:|---:|
| Zero Baseline | 0.3000 | 0.9399 | 87.50% |
| Two-Frame | 0.1667 | 0.6055 | 90.83% |
| State Machine | 0.1750 | 0.6258 | 90.83% |
| Multi-Frame | **0.1333** | **0.5164** | **92.50%** |
| Hybrid | 0.1667 | 0.5774 | 90.00% |

#### Preliminary Non-Empty Queue Performance

| Method | MAE | RMSE | Accuracy |
|---|---:|---:|---:|
| Zero Baseline | 2.4000 | 2.6583 | 0.00% |
| Two-Frame | 1.2667 | 1.6931 | 33.33% |
| State Machine | 1.3333 | 1.7512 | 33.33% |
| Multi-Frame | **1.0667** | **1.4606** | **40.00%** |
| Hybrid | 1.3333 | 1.6330 | 20.00% |

#### Preliminary Event Timing Results

| Method | Stop Events Matched | Resume Events Matched | Mean Resume Delay |
|---|---:|---:|---:|
| Two-Frame | 2/4 | 2/4 | 0.00 s |
| State Machine | 1/4 | 1/4 | +0.70 s |
| Multi-Frame | 1/4 | 2/4 | +1.10 s |
| Hybrid | 2/4 | 2/4 | +0.60 s |

These holdout results are preliminary because manual annotation verification and event-to-track association review are incomplete.

The multi-frame method currently achieves the lowest holdout MAE.

The hybrid method does not consistently outperform all comparison methods.

The high proportion of empty-queue samples also limits the interpretation of overall accuracy.

## Discussion

The experimental results demonstrate that motion classification performance depends on the characteristics of the traffic scene, vehicle tracking quality, and temporal decision rules.

The reviewed diagnostic test suggests that combining long-window and short-window motion estimates can improve queue estimation and movement-resumption detection compared with the conventional multi-frame method.

However, the development and preliminary holdout results do not demonstrate consistent superiority of the hybrid method.

The two-frame baseline remains competitive, particularly for rapid motion transitions, while the state-machine and multi-frame methods provide useful alternatives for stable motion classification.

The results highlight the importance of evaluating both queue-count accuracy and event timing rather than relying on a single performance metric.

## Repository Structure

| File or Directory | Purpose |
|---|---|
| `detector.py` | Vehicle detection |
| `tracker.py` | Vehicle tracking |
| `src/common.py` | Shared data and ROI utilities |
| `src/two_frame_baseline.py` | Two-frame baseline |
| `state_machine.py` | State-machine classification |
| `multi_frame_trend.py` | Multi-frame motion estimation |
| `hybrid_motion.py` | Proposed hybrid method |
| `src/annotation_tool.py` | Manual annotation |
| `src/evaluate_counts.py` | Queue-count evaluation |
| `src/evaluate_events.py` | Event timing evaluation |
| `src/evaluate_comparison.py` | Comparative evaluation |
| `src/visualizer.py` | Video visualization |
| `configs/` | ROI and method configurations |
| `data/` | Annotation data |
| `results/` | Predictions, metrics and figures |
| `docs/` | Technical documentation |
| `tests/` | Unit tests |
| `review_tools/` | Review and comparison utilities |
| `run_comparison.ps1` | Automated comparison workflow |
| `tune_hybrid.py` | Development parameter selection |
| `summarize_development.py` | Development results aggregation |
| `summarize_holdout.py` | Holdout results aggregation |
| `dataset_info.md` | Dataset documentation |
| `model_weights.md` | Model source and reproducibility details |
| `requirements.txt` | Python dependencies |

## Installation

Python 3.12 was used during development.

```powershell
git clone https://github.com/mariammgamall/CV-Final-Project.git
cd CV-Final-Project

python -m venv .venv

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements file records the package versions installed in the integration environment.

### Main Dependencies

| Package | Purpose |
|---|---|
| Ultralytics | YOLO detection and tracking |
| OpenCV | Video processing and visualization |
| NumPy | Numerical calculations |
| Pandas | Trajectory and annotation processing |
| LAP | Tracking association |
| Matplotlib | Evaluation figures |

### Clean Environment Validation

Installation was successfully tested in a fresh Python 3.12 virtual environment on Windows.

- All required packages installed successfully.
- No broken dependencies were reported by `pip check`.
- All 12 unit tests passed.
- Full detector inference in the fresh environment was not revalidated.

## Reproducing the Evaluation

Run the following commands from the repository root.

The supplied tracking CSV files allow motion classification and evaluation without repeating detector inference.

### Run the Automated Comparison

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_comparison.ps1 `
    -Python ".\.venv\Scripts\python.exe" `
    -Tracks "tracks.csv" `
    -Clip "cam4_dev_001_raw" `
    -Frames 430 `
    -Truth "ground_truth.csv" `
    -Events "stop_events.csv" `
    -Out "results/reproduction/dev001"
```

The workflow runs all four motion methods using the shared tracks and produces queue-count and event-timing metrics.

The default hybrid parameters correspond to the frozen development-selected configuration.

### Generate Development Summary

```powershell
.\.venv\Scripts\python.exe summarize_development.py
```

### Generate Preliminary Holdout Summary

```powershell
.\.venv\Scripts\python.exe summarize_holdout.py
```

The summary scripts aggregate existing per-clip evaluation outputs and generate comparison figures.

### Run Unit Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The unit tests cover:

- Stationary vehicle classification
- Moving vehicle classification
- Movement-resumption detection
- Small position fluctuations
- Tracking-gap handling
- Prediction coverage
- Duplicate observation rejection
- ROI configuration
- ROI membership
- Queue counting and unknown states
- Invalid track coordinates
- Visualization dimensions

## Visualization

The visualization module displays:

- Vehicle bounding boxes
- Vehicle tracking IDs
- Motion classification states
- ROI membership
- Target lane boundaries
- Estimated stopped vehicle counts

### Qualitative Development Comparison

![Development Comparison](docs/comparison_dev_frame150.png)

### Qualitative Reviewed Test Comparison

![Reviewed Test Comparison](docs/comparison_test_frame250.png)

### Reproduce the Hybrid Visualization

Download the reviewed test raw video from the dataset folder and place it inside the `data/` directory.

```powershell
.\.venv\Scripts\python.exe src/visualizer.py `
    --video "data/cam4_test_001_raw.mp4" `
    --tracks "test_tracks.csv" `
    --states "results/final_reviewed_test/hybrid_motion.csv" `
    --roi "configs/roi_config_raw.json" `
    --clip-id "cam4_test_001_raw" `
    --method "hybrid_motion" `
    --title "Proposed Hybrid Motion Method" `
    --out "results/reproduction/reviewed_test_hybrid.mp4"
```

Additional visualization outputs are available through the linked Google Drive folders.

See [Post-Review Visualization Documentation](docs/post_review_visualization.md) for further details.

## Limitations

- The dataset covers one camera and a limited number of traffic scenarios.
- Image-space motion thresholds depend on camera perspective.
- Small vehicles, occlusion and tracking fragmentation can affect queue estimation.
- Duplicate or merged detections can affect the estimated number of stopped vehicles.
- Temporal smoothing may introduce detection delays.
- Manual annotation and event-to-track association contain uncertainty.
- Holdout annotations require further verification.
- Overall accuracy can be inflated by empty-queue samples.
- The proposed hybrid method does not consistently outperform all baselines.
- Real-time deployment performance has not been established.

The project is a research prototype and does not establish generalization to other intersections or real-world traffic signal control performance.

## Future Work

- Expand the dataset to additional cameras and intersections.
- Include more non-empty queue scenarios.
- Improve vehicle detection and track continuity.
- Introduce perspective-aware motion estimation.
- Investigate adaptive motion thresholds.
- Improve stop and resume event detection.
- Evaluate computational efficiency and real-time performance.
- Extend queue estimation to multiple traffic approaches.
- Integrate pedestrian detection and crossing-intention estimation.
- Extend queue estimation to adaptive traffic signal control.

## Research References and Resources

The project builds on previous research in vehicle counting, traffic monitoring, temporal motion estimation, and multi-object tracking.

### Related Research

- Umair et al. (2021): vision-based traffic monitoring and vehicle motion estimation.
- Shirazi and Morris (2015): intersection vehicle counting and motion-based traffic analysis.
- Kim and Kang (2026): trajectory-based motion analysis, considered as inspiration for multi-frame motion estimation.
- Zhang et al. (2022): ByteTrack: Multi-Object Tracking by Associating Every Detection Box.

### Supporting Resources

- [ByteTrack Research Paper](https://arxiv.org/abs/2110.06864)
- [ByteTrack Official Repository](https://github.com/ifzhang/ByteTrack)
- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [VisDrone Dataset](https://github.com/VisDrone/VisDrone-Dataset)
- [Pretrained VisDrone YOLO11m Model](https://huggingface.co/dronefreak/visdrone-yolov11m)
- [NGSIM Lankershim Dataset](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Program-Lankershi/uv3e-y54k)

## Conclusion

This project presents a comparative framework for vision-based stopped vehicle queue estimation using shared vehicle trajectories and multiple motion classification methods.

The proposed hybrid method combines long-window and short-window regression estimates to investigate the trade-off between stable stop detection and responsive movement-resumption detection.

The reviewed diagnostic results demonstrate potential improvements in queue-count estimation and resume-event matching compared with the conventional multi-frame method.

However, the results across different clips highlight that no single method consistently dominates all evaluation metrics.

Further annotation verification, larger datasets, and additional independent evaluation are required to establish the reliability and generalizability of the proposed approach.

## Project Team

- Mariam Gamal
- Nancy Ahmed
- Marisia Michael
- Karen Labib

**Egypt-Japan University of Science and Technology (E-JUST)**  
**Computer Science and Engineering Department**  
**Fall 2026**