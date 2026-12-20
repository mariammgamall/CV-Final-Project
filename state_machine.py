import pandas as pd
import math
import argparse
from pathlib import Path
INPUT_FILE = "tracks.csv"
OUTPUT_FILE = "predictions_state_machine.csv"

T_STOP = 1.0
T_MOVE = 1.5

STOP_CONFIRM = 3
MOVE_CONFIRM = 2

def calculate_distance(previous_position, current_position):

    dx = current_position[0] - previous_position[0]
    dy = current_position[1] - previous_position[1]

    distance = math.sqrt(dx**2 + dy**2)

    return distance

def classify_track(track):

    track = track.sort_values("frame_idx")

    # Initial state
    state = "unknown"

    stop_counter = 0
    move_counter = 0

    previous_position = None
    previous_frame = None

    predictions = []

    for _, row in track.iterrows():

        frame_idx = int(row["frame_idx"])

        current_position = (
            row["x_center"],
            row["y_center"]
        )

        # First observation or missing-frame gap
        if (
            previous_frame is None
            or frame_idx != previous_frame + 1
        ):
            state = "unknown"
            stop_counter = 0
            move_counter = 0

            previous_position = current_position
            previous_frame = frame_idx

            predictions.append(state)
            continue

        # Calculate movement between consecutive frames
        distance = calculate_distance(
            previous_position,
            current_position
        )

        # State machine logic
        if distance <= T_STOP:

            stop_counter += 1
            move_counter = 0

        elif distance >= T_MOVE:

            move_counter += 1
            stop_counter = 0

        else:
            stop_counter = 0
            move_counter = 0

        # Confirm stopping
        if stop_counter >= STOP_CONFIRM:
            state = "stopped"
            stop_counter = 0

        # Confirm moving
        elif move_counter >= MOVE_CONFIRM:
            state = "moving"
            move_counter = 0

        previous_position = current_position
        previous_frame = frame_idx

        predictions.append(state)

    return predictions

def main():

    # Allow custom input and output paths.
    parser = argparse.ArgumentParser(
        description="Two-threshold vehicle state classification"
    )

    parser.add_argument("--tracks", default=INPUT_FILE)
    parser.add_argument("--out", default=OUTPUT_FILE)

    args = parser.parse_args()

    # Read the input CSV.
    df = pd.read_csv(args.tracks)

    # Support the shared tracking format and original sample data.
    if {"x", "y"}.issubset(df.columns):
        df["x_center"] = df["x"]
        df["y_center"] = df["y"]

    # Check required columns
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

    # Sort the data
    df = df.sort_values(
        ["clip_id", "track_id", "frame_idx"]
    ).copy()

    # Initialize predictions
    df["state"] = "unknown"

    # Classify each vehicle separately
    for _, indices in df.groupby(
        ["clip_id", "track_id"]
    ).groups.items():

        track = df.loc[indices]

        df.loc[indices, "state"] = classify_track(track)

    # Prepare output using the shared project format
    output = df[
        ["clip_id", "frame_idx", "track_id", "state"]
    ].copy()

    output.insert(3, "method", "state_machine")

    # Save predictions using the selected output path.
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output.to_csv(output_path, index=False)

    print("State Machine completed successfully!")
    print(f"Output saved to: {output_path}")
    print(f"Total predictions: {len(output)}")
    print(output["state"].value_counts())

if __name__ == "__main__":
    main()