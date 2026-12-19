# File Formats

## General Conventions

- The development clip ID is `cam4_dev_001_raw`.
- Frame indices start at `0` for each clip.
- Timestamps are measured in seconds from the start of the clip.
- All coordinates are expressed in original video pixels.
- The development clip resolution is 640 × 480 pixels.
- The ROI configuration is `configs/roi_config_raw.json`.

## Vehicle Tracks

`tracks.csv` contains one row per tracked vehicle per frame.

```csv
clip_id,frame_idx,track_id,x,y,w,h
```

- `track_id`: Vehicle identifier assigned by ByteTrack within a clip.
- `x`, `y`: Bounding box center coordinates.
- `w`, `h`: Bounding box width and height in pixels.

## Ground Truth

`ground_truth.csv` contains one row per annotated frame.

```csv
clip_id,frame_idx,timestamp_s,stopped_count
```

- Manual annotations are recorded every 10 frames (approximately one second).
- `stopped_count` is the number of stopped vehicles whose centers are inside the selected lane ROI.
- Moving vehicles and vehicles in adjacent lanes are excluded.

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

## Predictions

All three prediction files use the same columns:

```csv
clip_id,frame_idx,track_id,method,state
```

Each row records the state of one tracked vehicle in one frame.

Allowed states are `stopped`, `moving`, and `unknown`.