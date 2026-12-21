"""Compare vehicle motion classification methods on a selected clip."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_tracks, load_roi, queue_counts
from common import validate_track_geometry
from evaluate_counts import evaluate_counts
from evaluate_events import evaluate_events


KEYS = ["clip_id", "frame_idx", "track_id"]


def summarize_counts(ground_truth, counts, method, clip_id):
    """Evaluate all annotations and non-empty queues separately."""

    results = []

    subsets = {
        "all_frames": ground_truth,
        "non_empty_queue": ground_truth[
            ground_truth["stopped_count"] > 0
        ]
    }

    for scope, truth in subsets.items():

        if truth.empty:
            metrics = {
                "evaluated_frames": 0,
                "mae": np.nan,
                "rmse": np.nan,
                "exact_count_accuracy_pct": np.nan,
                "overestimated_frames": 0,
                "underestimated_frames": 0
            }

        else:
            _, metrics = evaluate_counts(truth, counts)

        results.append({
            "method": method,
            "clip_id": clip_id,
            "scope": scope,
            **metrics
        })

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Compare queue counting and motion classification methods"
    )

    parser.add_argument("--tracks", required=True)
    parser.add_argument("--roi", required=True)
    parser.add_argument("--ground-truth", default="ground_truth.csv")
    parser.add_argument("--events", default="stop_events.csv")
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--out-dir", default="results/evaluation")

    args = parser.parse_args()

    # Load the shared tracking data and ROI.
    tracks = load_tracks(args.tracks, args.clip_id)
    roi = load_roi(args.roi)

    validate_track_geometry(
        tracks, roi, args.frame_count
    )

    ground_truth = pd.read_csv(
        args.ground_truth, dtype={"clip_id": str}
    )

    ground_truth = ground_truth[
        ground_truth["clip_id"] == args.clip_id
    ].copy()

    if ground_truth.empty:
        raise ValueError("No ground truth for selected clip")

    events = pd.read_csv(
        args.events, dtype={"clip_id": str}
    )

    output_dir = Path(args.out_dir) / args.clip_id
    output_dir.mkdir(parents=True, exist_ok=True)

    track_keys = set(
        tracks[KEYS].itertuples(index=False, name=None)
    )

    count_results = []
    event_results = []
    evaluated_methods = set()

    # Naive baseline: always predict an empty queue.
    zero_counts = pd.DataFrame({
        "clip_id": args.clip_id,
        "frame_idx": range(args.frame_count),
        "queue_count": 0
    })

    count_results.extend(
        summarize_counts(
            ground_truth,
            zero_counts,
            "zero_count_baseline",
            args.clip_id
        )
    )

    zero_counts.to_csv(
        output_dir / "queue_counts_zero_baseline.csv",
        index=False
    )

    # Evaluate each motion classification method.
    for path in args.predictions:

        states = pd.read_csv(
            path, dtype={"clip_id": str}
        )

        states = states[
            states["clip_id"] == args.clip_id
        ].copy()

        if states.empty or states["method"].nunique() != 1:
            raise ValueError(f"Invalid prediction file: {path}")

        method = states["method"].iloc[0]

        if method in evaluated_methods:
            raise ValueError(f"Duplicate method: {method}")

        evaluated_methods.add(method)

        state_keys = set(
            states[KEYS].itertuples(index=False, name=None)
        )

        if (
            states.duplicated(KEYS).any()
            or state_keys != track_keys
        ):
            raise ValueError(
                f"Tracking observations do not match: {method}"
            )

        # Apply identical queue counting rules to every method.
        counts = queue_counts(
            tracks,
            states,
            roi["roi_polygon"],
            args.frame_count,
            args.clip_id
        )

        counts.to_csv(
            output_dir / f"queue_counts_{method}.csv",
            index=False
        )

        comparison, _ = evaluate_counts(
            ground_truth, counts
        )

        comparison.to_csv(
            output_dir / f"count_comparison_{method}.csv",
            index=False
        )

        count_results.extend(
            summarize_counts(
                ground_truth, counts, method, args.clip_id
            )
        )

        event_comparison, event_summary = evaluate_events(
            events,
            states,
            args.clip_id,
            method,
            args.fps,
            args.window
        )

        event_comparison.to_csv(
            output_dir / f"event_comparison_{method}.csv",
            index=False
        )

        event_results.append(event_summary)

    count_summary = pd.DataFrame(count_results)

    event_summary = pd.concat(
        event_results, ignore_index=True
    )

    count_summary.to_csv(
        output_dir / "count_metrics.csv",
        index=False
    )

    event_summary.to_csv(
        output_dir / "event_metrics.csv",
        index=False
    )

    print("\nQUEUE COUNT COMPARISON")
    print(count_summary.round(4).to_string(index=False))

    print("\nEVENT TIMING COMPARISON")
    print(event_summary.round(4).to_string(index=False))

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()