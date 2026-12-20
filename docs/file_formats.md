# File Formats

## General Conventions

- The development clip ID is `cam4_dev_001_raw`.
- The test clip ID is `cam4_test_001_raw`.
- Both raw clips have a resolution of 640 x 480 pixels and a frame rate of 10 FPS.
- Frame indices start at `0` for each clip.
- Timestamps are measured in seconds from the start of the clip.
- All coordinates are expressed in original video pixels.
- The ROI configuration is `configs/roi_config_raw.json`.

## Vehicle Tracks

`tracks.csv` contains one row per tracked vehicle per frame.

```csv
clip_id,frame_idx,track_id,x,y,w,h
```

- `track_id`: Vehicle identifier assigned by ByteTrack within a clip.
- `x`, `y`: Bounding box center coordinates.
- `w`, `h`: Bounding box width and height in pixels.
- The combination of `clip_id`, `frame_idx`, and `track_id` uniquely identifies each tracking observation.
- All three classification methods must use the same tracking observations for each clip.

## Ground Truth

`ground_truth.csv` contains one row per annotated frame.

```csv
clip_id,frame_idx,timestamp_s,stopped_count
```

- Manual annotations are recorded every 10 frames (one second).
- `stopped_count` is the number of stopped vehicles whose centers are inside the selected lane ROI.
- Moving vehicles and vehicles in adjacent lanes are excluded.
- The combination of `clip_id` and `frame_idx` uniquely identifies each annotation.
- Sustained forward movement, including slow creeping, is excluded from stopped vehicle counts.

### Annotation Coverage

| Clip ID | Total Frames | Sampling Interval | Annotated Frames |
|---|---:|---:|---:|
| `cam4_dev_001_raw` | 430 | 10 frames | 43 |
| `cam4_test_001_raw` | 600 | 10 frames | 60 |
| **Total** | | | **103** |

## Stop Events

`stop_events.csv` contains one row per manually annotated stop event.

```csv
clip_id,manual_vehicle_id,stop_frame_idx,resume_frame_idx,track_id
```

- Assign a manual vehicle ID during annotation, such as `v01`.
- `stop_frame_idx` is the first frame in which the vehicle is observed to be stationary.
- `resume_frame_idx` is the first frame in which the vehicle resumes movement.
- Stop and resume events are annotated at individual-frame resolution.
- A vehicle is considered stopped from `stop_frame_idx` up to, but excluding, `resume_frame_idx`.
- Leave `track_id` empty until the vehicle is matched to its ByteTrack track.
- Leave `resume_frame_idx` empty if the vehicle is still stopped when the clip ends.
- Manual vehicle IDs are unique within each clip.
- A vehicle may have multiple stop events if it stops, resumes movement, and stops again.
- Manual vehicle IDs are matched to ByteTrack IDs using vehicle locations and trajectory continuity.
- Unmatched tracks must not be assigned arbitrary tracking IDs.

## Predictions

All three prediction files use the same columns:

```csv
clip_id,frame_idx,track_id,method,state
```

Each row records the state of one tracked vehicle in one frame.

Allowed states are `stopped`, `moving`, and `unknown`.

## Queue Count Predictions

Queue count files use the following format:

```csv
clip_id,frame_idx,queue_count
```

- `queue_count` is the number of tracked vehicles classified as stopped whose centers are inside the selected lane ROI.
- Frames without stopped vehicles must have a queue count of zero.
- Predictions are matched to ground truth using `clip_id` and `frame_idx`.

## Evaluation

The development clip is used for implementation and parameter tuning.
The test clip is reserved for independent final evaluation.

Queue count evaluation metrics include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Exact Count Accuracy
- Overestimated Frames
- Underestimated Frames

Matched vehicle IDs allow predicted stop and resume events to be
compared against annotated events.

Unmatched events must be reported rather than treated as zero-delay detections.

Development and test results must be reported separately.