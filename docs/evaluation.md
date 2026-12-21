# Evaluation Protocol

## Experimental Setup

The three motion classification methods are evaluated using
the same vehicle tracks, lane ROI, and manual annotations.

The development clip is used for parameter selection.
The independent test clip is used for final evaluation with
the selected parameters held fixed.

Both clips have a frame rate of 10 FPS.

## Queue Count Evaluation

Predicted queue counts are compared against manual ground
truth at the annotated frames using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Exact Count Accuracy
- Overestimated and underestimated frame counts

Two evaluation scopes are reported:

- `all_frames`: All manually annotated frames.
- `non_empty_queue`: Annotated frames containing at least
  one stopped vehicle.

A zero-count baseline always predicts an empty queue.
It is included to assess performance against a naive
prediction strategy.

## Event Timing Evaluation

Predicted transitions from moving to stopped and from
stopped to moving are compared against annotated stop
and resume events.

Events are matched using the corresponding ByteTrack ID,
event type, and a fixed matching window of 20 frames
(2 seconds).

The nearest available predicted transition is matched
without reusing the same transition.

Detection delay is calculated as:

```text
Delay (frames) = Predicted frame - Ground truth frame
Delay (seconds) = Delay (frames) / FPS
```

- Positive delay indicates late detection.
- Negative delay indicates early detection.
- Zero delay indicates detection at the annotated frame.

Transitions are not inferred across missing frames or
unknown states.

Unmatched events are reported separately and excluded
from mean delay calculations. Event match rates must
therefore be considered alongside timing errors.

The zero-count baseline is evaluated for queue counts
only.

## Running the Evaluation

After integrating the shared project files, run the
comparison script from the repository root:

```bash
python src/evaluate_comparison.py --tracks tracks.csv --roi configs/roi_config_raw.json --ground-truth ground_truth.csv --events stop_events.csv --clip-id cam4_dev_001_raw --frame-count 430 --predictions results/dev/predictions_two_frame.csv results/dev/predictions_state_machine_tuned.csv results/dev/predictions_multi_frame_trend.csv --out-dir results/evaluation
```

For the test clip, use its tracking and prediction files,
set the clip ID to `cam4_test_001_raw`, and set the frame
count to 600.

## Output Files

Results are saved in a separate directory for each clip:

```text
results/evaluation/<clip_id>/
```

The output includes:

- Frame-level queue count comparisons.
- Queue count predictions for each method.
- Event-level timing comparisons.
- `count_metrics.csv`: Queue count evaluation summary.
- `event_metrics.csv`: Stop and resume timing summary.

## Limitations

The evaluation uses two short clips from one fixed camera.
The results demonstrate performance under the selected
conditions and do not establish generalization across
different intersections.

Event timing measurements are affected by annotation
precision, detector localization errors, and tracking
interruptions.