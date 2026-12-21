"""Evaluate vehicle stop and resume detection timing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def extract_transitions(predictions):
    """Extract transitions between consecutive known motion states."""

    transitions = []

    for track_id, rows in predictions.groupby("track_id"):
        rows = rows.sort_values("frame_idx")

        previous_frame = None
        previous_state = None

        for row in rows.itertuples(index=False):
            # Do not infer transitions across missing frames.
            if (
                previous_frame is not None
                and row.frame_idx == previous_frame + 1
            ):
                if previous_state == "moving" and row.state == "stopped":
                    transitions.append({
                        "track_id": track_id,
                        "event_type": "stop",
                        "frame_idx": row.frame_idx
                    })

                elif previous_state == "stopped" and row.state == "moving":
                    transitions.append({
                        "track_id": track_id,
                        "event_type": "resume",
                        "frame_idx": row.frame_idx
                    })

            previous_frame = row.frame_idx
            previous_state = row.state

    return transitions


def validate_integer(value):
    """Validate a non-negative integer value."""

    value = float(value)

    if not np.isfinite(value) or value < 0 or value % 1 != 0:
        raise ValueError(f"Invalid integer value: {value}")

    return int(value)


def evaluate_events(events, predictions, clip_id, method,
                    fps=10, window=20):
    """Match annotated events to nearby predicted transitions."""

    if not np.isfinite(fps) or fps <= 0 or window < 0:
        raise ValueError("Invalid FPS or matching window")

    event_columns = [
        "clip_id", "manual_vehicle_id", "stop_frame_idx",
        "resume_frame_idx", "track_id"
    ]

    prediction_columns = [
        "clip_id", "frame_idx", "track_id", "method", "state"
    ]

    for column in event_columns:
        if column not in events.columns:
            raise ValueError(f"Missing event column: {column}")

    for column in prediction_columns:
        if column not in predictions.columns:
            raise ValueError(f"Missing prediction column: {column}")

    # Select the required clip and classification method.
    events = events[events["clip_id"] == clip_id].copy()

    predictions = predictions[
        (predictions["clip_id"] == clip_id)
        & (predictions["method"] == method)
    ].copy()


    if predictions.empty:
        raise ValueError("No predictions for selected clip and method")

    predictions["frame_idx"] = predictions["frame_idx"].map(
        validate_integer
    )

    predictions["track_id"] = predictions["track_id"].map(
        validate_integer
    )

    if predictions.duplicated(["frame_idx", "track_id"]).any():
        raise ValueError("Duplicate prediction observations")

    if not predictions["state"].isin(
        ["moving", "stopped", "unknown"]
    ).all():
        raise ValueError("Invalid movement state")

    if events.duplicated(
        ["manual_vehicle_id", "stop_frame_idx"]
    ).any():
        raise ValueError("Duplicate annotated stop events")

    transitions = extract_transitions(predictions)

    # Convert each annotated stop event into expected transitions.
    expected = []

    for row in events.itertuples(index=False):
        stop = validate_integer(row.stop_frame_idx)

        resume = None

        if pd.notna(row.resume_frame_idx) and row.resume_frame_idx != "":
            resume = validate_integer(row.resume_frame_idx)

            if resume <= stop:
                raise ValueError("Resume frame must follow stop frame")

        track_id = None

        if pd.notna(row.track_id) and row.track_id != "":
            track_id = validate_integer(row.track_id)

        for event_type, frame in [
            ("stop", stop),
            ("resume", resume)
        ]:
            if frame is None:
                continue

            expected.append({
                "clip_id": clip_id,
                "method": method,
                "manual_vehicle_id": row.manual_vehicle_id,
                "track_id": track_id,
                "event_type": event_type,
                "ground_truth_frame": frame
            })

    # Find candidate matches within the fixed matching window.
    candidates = []

    for i, event in enumerate(expected):
        if event["track_id"] is None:
            continue

        for j, transition in enumerate(transitions):

            if transition["track_id"] != event["track_id"]:
                continue

            if transition["event_type"] != event["event_type"]:
                continue

            distance = abs(
                transition["frame_idx"] - event["ground_truth_frame"]
            )

            if distance <= window:
                candidates.append((distance, i, j))

    # Match nearest events without reusing predicted transitions.
    candidates.sort()

    matches = {}
    used_transitions = set()

    for distance, i, j in candidates:
        if i not in matches and j not in used_transitions:
            matches[i] = j
            used_transitions.add(j)

    comparison = []

    for i, event in enumerate(expected):

        predicted_frame = None
        delay_frames = None
        delay_seconds = None

        if event["track_id"] is None:
            status = "unmatched_track_id"

        elif i not in matches:
            status = "no_matching_transition"

        else:
            predicted_frame = transitions[matches[i]]["frame_idx"]

            delay_frames = (
                predicted_frame - event["ground_truth_frame"]
            )

            delay_seconds = delay_frames / fps
            status = "matched"

        comparison.append({
            **event,
            "predicted_frame": predicted_frame,
            "delay_frames": delay_frames,
            "delay_seconds": delay_seconds,
            "status": status
        })

    comparison = pd.DataFrame(comparison, columns=[
        "clip_id", "method", "manual_vehicle_id",
        "track_id", "event_type", "ground_truth_frame",
        "predicted_frame", "delay_frames",
        "delay_seconds", "status"
    ])

    for column in ["delay_frames", "delay_seconds"]:
        comparison[column] = pd.to_numeric(
            comparison[column], errors="raise"
        )

    # Summarize stop and resume timing separately.
    summary = []

    for event_type in ["stop", "resume"]:

        rows = comparison[
            comparison["event_type"] == event_type
        ]

        matched = rows[rows["status"] == "matched"]

        summary.append({
            "method": method,
            "clip_id": clip_id,
            "event_type": event_type,
            "matching_window_frames": window,
            "expected_events": len(rows),
            "matched_events": len(matched),
            "unmatched_events": len(rows) - len(matched),
            "match_rate_pct": (
                len(matched) / len(rows) * 100
                if len(rows) else np.nan
            ),
            "mean_delay_frames": matched["delay_frames"].mean(),
            "mean_absolute_delay_frames": (
                matched["delay_frames"].abs().mean()
            ),
            "mean_delay_seconds": matched["delay_seconds"].mean(),
            "mean_absolute_delay_seconds": (
                matched["delay_seconds"].abs().mean()
            )
        })

    return comparison, pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate stop and resume detection timing"
    )

    parser.add_argument("--events", default="stop_events.csv")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--out-dir", default="results")

    args = parser.parse_args()

    events = pd.read_csv(args.events, dtype={"clip_id": str})

    predictions = pd.read_csv(
        args.predictions, dtype={"clip_id": str}
    )

    comparison, summary = evaluate_events(
        events,
        predictions,
        args.clip_id,
        args.method,
        args.fps,
        args.window
    )

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        output_dir / f"event_comparison_{args.method}_{args.clip_id}.csv",
        index=False
    )

    summary.to_csv(
        output_dir / f"event_metrics_{args.method}_{args.clip_id}.csv",
        index=False
    )

    print("\nEvent comparison:")
    print(comparison.to_string(index=False))

    print("\nEvaluation summary:")
    print(summary.to_string(index=False))

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()