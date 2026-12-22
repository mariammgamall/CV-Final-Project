# Post-Review Evaluation

## Purpose

Evaluate all three motion classification methods using
the corrected shared detection and tracking exports.

The development-selected Two-Frame threshold of 0.75 pixels/frame was explicitly passed for both clips. The original post-review export accidentally used the CLI default of 1.0; this revised evaluation restores the agreed threshold. The State Machine and Multi-Frame Trend parameters remain unchanged.

## Tracking Comparison

| Clip | Metric | Original | Corrected |
|---|---|---:|---:|
| Development | Observations | 5155 | 5143 |
| Development | Track IDs | 111 | 98 |
| Development | High-overlap pairs | 21 | 13 |
| Test | Observations | 13246 | 12628 |
| Test | Track IDs | 176 | 138 |
| Test | High-overlap pairs | 625 | 11 |

High-overlap pairs decreased by 98.24% on the reviewed
test clip. This is a diagnostic overlap measure,
not a detection precision or recall measurement.

## Queue Count Results

| Method | Original test MAE | Corrected test MAE | Corrected RMSE | Exact accuracy |
|---|---:|---:|---:|---:|
| Zero baseline | 1.6500 | 1.6500 | 2.3910 | 48.33% |
| Two-frame | 1.0167 | 0.4667 | 0.8367 | 63.33% |
| State machine | 1.1333 | 0.4167 | 0.8266 | 68.33% |
| Multi-frame trend | 1.2500 | 0.4000 | 0.7958 | 68.33% |

## Development Results

| Method | MAE | RMSE | Exact accuracy |
|---|---:|---:|---:|
| Two-frame | 0.0233 | 0.1525 | 97.67% |
| State machine | 0.0233 | 0.1525 | 97.67% |
| Multi-frame trend | 0.0233 | 0.1525 | 97.67% |

## Reviewed Test Event Matching

| Method | Stop matches | Resume matches |
|---|---:|---:|
| Two-frame | 4/5 | 5/5 |
| State machine | 1/5 | 1/5 |
| Multi-frame trend | 2/5 | 0/5 |

The matching window is 20 frames at 10 FPS.

## Interpretation

The corrected tracking exports substantially reduced
queue count errors across all three methods.

The proposed multi-frame method achieved the lowest queue count MAE on the reviewed test clip (0.4000 vehicles), compared with State Machine (0.4167) and Two-Frame (0.4667). The three motion methods tied on development MAE. The proposed method did not outperform Two-Frame on stop/resume matching; the latter matched four of five stop events and all five resume events, with mean absolute timing errors of 0.65 s and 0.86 s respectively.

Resume detection remains an important limitation.

## Experimental Validity

The detector issue was identified during test inspection.

These corrected results are therefore post-review
results, not an independent final evaluation.

A fresh holdout is required for independent validation.

## Result Files

- results/post_review/dev/
- results/post_review/test/
- docs/track_id_remapping.md
- tile_review.md

## Contributions

- Detector correction: Marisia.
- Track ID remapping, integration and evaluation: Nancy.
- Original motion classification methods: respective
  team contributors.
