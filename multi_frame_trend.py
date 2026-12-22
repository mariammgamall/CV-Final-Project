
import pandas as pd
import math
import argparse
from pathlib import Path
from collections import deque

INPUT_FILE = "tracks.csv"
OUTPUT_FILE = "predictions_multi_frame_trend.csv"

# Algorithm parameters
WINDOW_SIZE = 5
MAX_ALLOWED_GAP = 3

T_STOP = 0.5
T_MOVE = 1.5

STOP_CONFIRM = 3
MOVE_CONFIRM = 2


def calculate_speed(window):
    """
    Calculate vehicle speed using linear regression
    over multiple observations.
    """

    frames = [item[0] for item in window]
    x_positions = [item[1] for item in window]
    y_positions = [item[2] for item in window]

    mean_frame = sum(frames) / len(frames)
    mean_x = sum(x_positions) / len(x_positions)
    mean_y = sum(y_positions) / len(y_positions)

    denominator = sum(
        (frame - mean_frame) ** 2
        for frame in frames
    )

    if denominator == 0:
        return 0.0

    slope_x = sum(
        (frames[i] - mean_frame) *
        (x_positions[i] - mean_x)
        for i in range(len(frames))
    ) / denominator

    slope_y = sum(
        (frames[i] - mean_frame) *
        (y_positions[i] - mean_y)
        for i in range(len(frames))
    ) / denominator

    speed = math.sqrt(slope_x ** 2 + slope_y ** 2)

    return speed



def classify_track(track):

    track = track.sort_values("frame_idx")

    window = deque(maxlen=WINDOW_SIZE)

    state = "unknown"
    stop_counter = 0
    move_counter = 0
    previous_frame = None

    predictions = []

    for _, row in track.iterrows():

        frame = row["frame_idx"]
        x = row["x_center"]
        y = row["y_center"]

        # Detect large gaps between observations.
        if previous_frame is not None:
            gap = frame - previous_frame

            if gap > MAX_ALLOWED_GAP:
                window.clear()
                state = "unknown"
                stop_counter = 0
                move_counter = 0

        previous_frame = frame

        window.append((frame, x, y))

        # Wait until we have enough observations.
        if len(window) < WINDOW_SIZE:
            predictions.append(state)
            continue

        speed = calculate_speed(window)

        if speed <= T_STOP:
            stop_counter += 1
            move_counter = 0

        elif speed >= T_MOVE:
            move_counter += 1
            stop_counter = 0

        else:
            stop_counter = 0
            move_counter = 0

        if stop_counter >= STOP_CONFIRM:
            state = "stopped"

        elif move_counter >= MOVE_CONFIRM:
            state = "moving"

        predictions.append(state)

    return predictions


def main():

    parser = argparse.ArgumentParser(
        description="Multi-frame vehicle motion classification"
    )

    parser.add_argument("--tracks", default=INPUT_FILE)
    parser.add_argument("--out", default=OUTPUT_FILE)

    args = parser.parse_args()

    df = pd.read_csv(args.tracks)

    # Support both tracking CSV formats.
    if {"x", "y"}.issubset(df.columns):
        df["x_center"] = df["x"]
        df["y_center"] = df["y"]

    required_columns = [
        "clip_id",
        "frame_idx",
        "track_id",
        "x_center",
        "y_center"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df.sort_values(
        ["clip_id", "track_id", "frame_idx"]
    ).copy()

    df["state"] = "unknown"

    for _, indices in df.groupby(
        ["clip_id", "track_id"]
    ).groups.items():

        track = df.loc[indices]

        df.loc[indices, "state"] = classify_track(track)

    output = df[
        ["clip_id", "frame_idx", "track_id", "state"]
    ].copy()

    output.insert(3, "method", "multi_frame_trend")

    output_path = Path(args.out)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.to_csv(output_path, index=False)

    print("Multi-Frame Trend completed successfully!")
    print(f"Output saved to: {output_path}")
    print(f"Total predictions: {len(output)}")
    print(output["state"].value_counts())


if __name__ == "__main__":
    main()
