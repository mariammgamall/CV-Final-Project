# Track ID Remapping Review

## Problem

The corrected detection and tracking exports introduced
new track IDs after the tile-boundary duplicate detection fix.

The existing manual stop and resume annotations therefore
required updated track associations.

## Method

Old and new bounding boxes were compared on corresponding
frames using Intersection over Union (IoU).

Candidate associations required IoU >= 0.50.

All selected associations achieved 100% coverage of the
original track observations.

## Verified Mapping

| Clip | Vehicle | Old ID | New ID | Mean IoU | Matched observations |
|---|---|---:|---:|---:|---:|
| Development | v01 | 268 | 239 | 0.989 | 147/147 |
| Test | v01 | 214 | 189 | 1.000 | 463/463 |
| Test | v02 | 356 | 306 | 0.995 | 457/457 |
| Test | v03 | 568 | 477 | 0.998 | 416/416 |
| Test | v04 | 605 | 505 | 0.999 | 343/343 |

## Annotation Integrity

Only the track_id column in stop_events.csv was updated.

Manual vehicle identifiers, stop frames, resume frames,
and queue count annotations were preserved.

The six annotated stop/resume pairs remain unchanged.

Track IDs are run-local and must be verified again if
tracking is regenerated.

## References

- tile_review.md
- model_weights.md
- stop_events.csv
- tracks_meta.json
- test_tracks_meta.json

Implementation and evaluation commit: 6c04219.
