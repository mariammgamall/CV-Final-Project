# Duplicate detections at overlapping tile boundaries

Base: marisia/detection-tracking at 4b3a980. See [checkpoint and commands](model_weights.md).
The original evaluation should be retained. The team identified this issue on the test clip. These corrected results are a post-review rerun. Use a fresh holdout for independent validation.

## Diagnosis

In the raw test clip, the green car crosses the x=320 crop boundary. The horizontal origins for a 640-pixel frame are 0, 240 and 320. Vertical origins are 0 and 160. At test frame 250, projected predictions included the following boxes (rounded pixels and confidences).

| Crop origin | x1,y1,x2,y2 | label | confidence |
|---|---|---|---:|
| 0,0 | 304,250,320,271 | car | 0.669 |
| 240,0 | 304,251,336,271 | car | 0.649 |
| 320,160 | 320,252,336,269 | truck | 0.205 |

The left and right fragments barely overlap each other. Each has IoU below 0.50 with the full box. Even class-agnostic NMS retained all three. A fragment can outrank a complete detection. Earlier oversized cross-class suppression does not cover this case. Original test IDs 356, 571 and 596 represent the full and two partial views here. Development ID 571 belongs to a separate trajectory.

## Correction

Keep the source tile index through coordinate translation. Before global tile NMS, consider boxes within one pixel of an internal edge. Prefer an uncut box from another tile only when it spans that edge by at least two pixels, covers at least 60% of its own parallel span in common and matches the fragment at IoU >= 0.50 after projection into the fragment's crop. This last comparison avoids penalizing the hidden portion. Respect class-aware mode. The algorithm does not blacklist IDs, use a lane mask or change ByteTrack. A fragment without a supporting alternative survives. Real occlusions remain ambiguous.

## Evidence and limitations

The target check uses original center coordinates 300 < x < 340, 248 < y < 273 on frames 160–472 inclusive. This check is for auditing only. Of 313 frames, the old export had three tracks in 251, two in 59, one in three. The new export has exactly one (306) throughout. The previous development ID 571 has a corresponding 14-observation track (503) in the new development run. IDs can vary between executions.

| Clip | Frames | Observations | IDs | Gaps | High-overlap pairs |
|---|---:|---:|---:|---:|---:|
| Development, original | 430 | 5155 | 111 | 192 | 21 |
| Development, revised | 430 | 5143 | 98 | 187 | 13 |
| Test, original | 600 | 13246 | 176 | 478 | 625 |
| Test, revised | 600 | 12628 | 138 | 428 | 11 |

Each unordered pair in a frame with intersection / smaller area >= 0.80 counts once. This flags potential overlaps, including real occlusions. A gap is a jump of more than one frame within an ID. Neither measure estimates precision, recall or the number of unique physical vehicles.

CPU YOLO inference was cached once for every raw frame with its tile indices. Both merge variants and fresh ByteTrack instances were replayed in sequence per clip. Original replay keys matched the GitHub exports exactly, with at most 0.01 pixel difference. Direct corrected inference on test frame 250 and development frame 350 matched the cached replay. The raw-video SHA-256 values are:

- Development: 478fc0110dd90b2476749e213bf54f2f2feaac473216c26ac0bc39bb34592d67
- Test: adf593bbd8b6e594354d682d0ebf172feac8228bf76c174d21587452eed0f102

The JSONs include the weight digest and filter flag recorded by the audit runner. The normal tracker CLI emits its standard metadata. Recompute all prediction files and recheck mappings from manual vehicles to track IDs before evaluating counts or delays. Do not edit manual counts or stop times to fit predictions.
