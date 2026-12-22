import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd


METHOD = "hybrid_motion"


def calculate_speed(window):
    data = np.asarray(window, dtype=float)
    t = data[:, 0] - data[0, 0]
    t = t - t.mean()

    denominator = np.dot(t, t)

    if denominator == 0:
        return 0.0

    vx = np.dot(t, data[:, 1]) / denominator
    vy = np.dot(t, data[:, 2]) / denominator

    return float(np.hypot(vx, vy))


def classify(
    tracks,
    window_size=5,
    t_stop=0.5,
    t_move=1.5,
    stop_confirm=3,
    move_confirm=2,
    max_gap=3,
    resume_window=3
):
    if not 2 <= resume_window <= window_size:
        raise ValueError("Invalid window sizes")

    if not 0 <= t_stop < t_move:
        raise ValueError("Invalid motion thresholds")

    if min(stop_confirm, move_confirm, max_gap) < 1:
        raise ValueError("Invalid confirmation or gap")

    keys = ["clip_id", "frame_idx", "track_id"]

    if tracks.duplicated(keys).any():
        raise ValueError("Duplicate tracking observations")

    if not np.isfinite(
        tracks[["frame_idx", "x", "y"]].to_numpy()
    ).all():
        raise ValueError("Invalid tracking observations")

    predictions = []

    for (clip_id, track_id), group in tracks.groupby(
        ["clip_id", "track_id"]
    ):
        group = group.sort_values("frame_idx")

        window = deque(maxlen=window_size)
        state = "unknown"
        stop_counter = 0
        move_counter = 0
        previous_frame = None

        for row in group.itertuples(index=False):

            frame = int(row.frame_idx)

            if previous_frame is not None:
                gap = frame - previous_frame

                if gap > max_gap:
                    window.clear()
                    state = "unknown"
                    stop_counter = 0
                    move_counter = 0

            window.append(
                (frame, float(row.x), float(row.y))
            )

            long_speed = None
            short_speed = None

            if len(window) == window_size:
                long_speed = calculate_speed(window)

            if len(window) >= resume_window:
                short_speed = calculate_speed(
                    list(window)[-resume_window:]
                )

            moving_evidence = (
                short_speed is not None
                and short_speed >= t_move
            )

            stopped_evidence = (
                long_speed is not None
                and short_speed is not None
                and long_speed <= t_stop
                and short_speed <= t_stop
            )

            if moving_evidence:
                move_counter += 1
                stop_counter = 0

                if move_counter >= move_confirm:
                    state = "moving"

            elif stopped_evidence:
                stop_counter += 1
                move_counter = 0

                if stop_counter >= stop_confirm:
                    state = "stopped"

            else:
                stop_counter = 0
                move_counter = 0

            predictions.append({
                "clip_id": clip_id,
                "frame_idx": frame,
                "track_id": track_id,
                "method": METHOD,
                "state": state
            })

            previous_frame = frame

    columns = keys + ["method", "state"]

    return pd.DataFrame(
        predictions, columns=columns
    ).sort_values(keys).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--tracks", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--resume-window", type=int, default=3)
    parser.add_argument("--t-stop", type=float, default=0.5)
    parser.add_argument("--t-move", type=float, default=1.5)
    parser.add_argument("--stop-confirm", type=int, default=3)
    parser.add_argument("--move-confirm", type=int, default=2)
    parser.add_argument("--max-gap", type=int, default=3)

    args = parser.parse_args()

    tracks = pd.read_csv(args.tracks)

    predictions = classify(
        tracks,
        window_size=args.window_size,
        resume_window=args.resume_window,
        t_stop=args.t_stop,
        t_move=args.t_move,
        stop_confirm=args.stop_confirm,
        move_confirm=args.move_confirm,
        max_gap=args.max_gap
    )

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(output, index=False)

    print(f"Saved {len(predictions)} predictions")
    print(predictions["state"].value_counts())


if __name__ == "__main__":
    main()
