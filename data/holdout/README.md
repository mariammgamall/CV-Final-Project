# Holdout Annotation Review

Both raw holdout clips contain 600 frames at 10 FPS.

All 120 sampled frames were visually reviewed using the original
raw footage and the saved ROI. Consecutive frames around motion
transitions were inspected using AI-assisted visual review and
Python-based image template matching, independently of classifier
predictions.

## Reviewed stop events

| Clip | Vehicle | Stop frame | Resume frame | Track ID |
|---|---|---:|---:|---|
| Holdout 002 | Red car | 230 | 335 | 514 |
| Holdout 002 | White truck | 251 | 346 | Unmatched |
| Holdout 002 | Blue car | 288 | 360 | Unmatched |
| Holdout 002 | Green car | 293 | 374 | Unmatched |

Holdout 001 contains no observed stationary vehicles inside the ROI.

The reviewed annotations contain 120 sampled frames, including
15 non-empty queue samples, with a maximum stopped count of four.

The event boundaries are visual estimates with uncertainty of
several frames due to image resolution and slow movement.

Track 460 was not used for event matching because its bounding
box expanded from approximately 62 to 103 pixels during the
queue, making individual vehicle association unreliable.

Unmatched vehicles remain in the queue-count ground truth.
Their events are retained when reporting event matching coverage.

No classification parameters were adjusted using the holdout data.
