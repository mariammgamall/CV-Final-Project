"""Independent development-only comparison using the team's unchanged inputs.
Place this file in review_tools/ and run from the project root.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (KEYS, load_tracks, load_states, load_roi, validate_track_geometry,
                    queue_counts, in_roi, join_states)
from two_frame_baseline import run

GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracks", required=True)
    p.add_argument("--roi", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--state-machine", required=True)
    p.add_argument("--motion-trend", required=True)
    p.add_argument("--clip-id", default="cam4_dev_001_raw")
    p.add_argument("--frame-count", type=int, default=430)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tracks = load_tracks(a.tracks, a.clip_id)
    roi = load_roi(a.roi)
    validate_track_geometry(tracks, roi, a.frame_count)
    poly = roi["roi_polygon"]
    truth = pd.read_csv(a.truth)
    truth = truth.loc[truth.clip_id == a.clip_id].copy()
    if truth.empty or truth.duplicated(["clip_id", "frame_idx"]).any():
        raise ValueError("Empty or duplicate manual count labels")
    for col in ["frame_idx", "stopped_count"]:
        v = pd.to_numeric(truth[col], errors="raise")
        if not np.isfinite(v).all() or (v < 0).any() or (v % 1 != 0).any():
            raise ValueError(f"Invalid {col}")
        truth[col] = v.astype(int)
    if (truth.frame_idx >= a.frame_count).any():
        raise ValueError("Ground truth frame outside clip")
    truth = truth.sort_values("frame_idx")
    def score(q):
        matched = truth.merge(q, on=["clip_id", "frame_idx"], validate="one_to_one")
        if len(matched) != len(truth):
            raise ValueError("Missing queue counts on annotated frames")
        e = matched.queue_count - matched.stopped_count
        return dict(labeled_frames=len(e), queue_count_mae=abs(e).mean(),
                    exact_count_frames=int((e == 0).sum()),
                    overcount_frames=int((e > 0).sum()), undercount_frames=int((e < 0).sum()))
    def counts(pred):
        return queue_counts(tracks, pred, poly, a.frame_count, a.clip_id)
    sweep = []
    for th in GRID:
        sweep.append(dict(threshold_px_per_frame=th, **score(counts(run(tracks, th)))))
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(out / "two_frame_dev_threshold_sweep.csv", index=False)
    # Select only on development MAE. For a tie, choose closest to the original 1.0.
    selected = min(sweep.to_dict("records"),
                   key=lambda r: (r["queue_count_mae"], abs(r["threshold_px_per_frame"] - 1), r["threshold_px_per_frame"]))
    th = selected["threshold_px_per_frame"]
    pred = run(tracks, th)
    pred.to_csv(out / "predictions_two_frame.csv", index=False)
    preds = {"two_frame": pred,
             "state_machine": load_states(a.state_machine, a.clip_id, "state_machine"),
             "multi_frame_trend": load_states(a.motion_trend, a.clip_id, "multi_frame_trend")}
    comparison = truth.copy()
    summary = []
    for method, pred in preds.items():
        q = counts(pred)
        q.to_csv(out / f"queue_counts_{method}.csv", index=False)
        comparison = comparison.merge(
            q.rename(columns={"queue_count": method, "unknown_count": method + "_unknown"}),
            on=["clip_id", "frame_idx"], validate="one_to_one")
        summary.append(dict(method=method, **score(q),
                            notes=f"threshold={th:g} px/frame (development-selected)" if method == "two_frame" else "supplied settings; not retuned"))
    # Optional naive baseline counts all tracked vehicles inside the same ROI.
    inside = tracks.loc[[in_roi(x,y,poly) for x,y in zip(tracks.x,tracks.y)]]
    naive = inside.groupby("frame_idx").size().reindex(range(a.frame_count),fill_value=0).rename("queue_count").reset_index()
    naive.insert(0,"clip_id",a.clip_id)
    comparison = comparison.merge(naive.rename(columns={"queue_count":"count_all_roi"}),on=["clip_id","frame_idx"],validate="one_to_one")
    summary.append(dict(method="count_all_roi", **score(naive),notes="optional naive baseline; no motion classification"))
    pd.DataFrame(summary).to_csv(out / "development_comparison.csv", index=False)
    comparison.to_csv(out / "development_labeled_frame_comparison.csv", index=False)
    print(f"Selected Two-Frame threshold: {th:g} px/frame (development only)")
    print(pd.DataFrame(summary).to_string(index=False))

if __name__ == "__main__":
    main()
