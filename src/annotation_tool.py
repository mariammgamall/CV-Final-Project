import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


# Ground truth CSV column names.
COUNT_COLUMNS = [
    "clip_id", "frame_idx", "timestamp_s", "stopped_count"
]

# Stop event CSV column names.
EVENT_COLUMNS = [
    "clip_id", "manual_vehicle_id",
    "stop_frame_idx", "resume_frame_idx", "track_id"
]

# Record queue counts every 10 frames.
FRAME_STEP = 10


def load_csv(path, columns):
    """Load existing annotations and validate CSV columns."""

    if not path.exists() or path.stat().st_size == 0:
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != columns:
            raise ValueError(f"Unexpected columns in {path}")

        return list(reader)


def save_csv(path, columns, rows):
    """Save annotations using a temporary file."""

    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


def main():
    # Read command-line arguments.
    parser = argparse.ArgumentParser(
        description="Manual vehicle queue annotation tool"
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--roi", required=True)

    args = parser.parse_args()

    # Extract the clip ID from the video filename.
    video_path = Path(args.video)
    clip_id = video_path.stem

    # Load ROI configuration.
    with open(args.roi, encoding="utf-8") as file:
        config = json.load(file)

    # Open the input video.
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Cannot open video")

    try:
        # Read video metadata.
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if not np.isfinite(fps) or fps <= 0 or total_frames <= 0:
            raise ValueError("Invalid video metadata")

        # Validate video and ROI dimensions.
        if (width, height) != (
            config["frame_width"], config["frame_height"]
        ):
            raise ValueError(
                "Video and ROI dimensions do not match"
            )

        polygon = np.array(
            config["roi_polygon"], dtype=np.int32
        )

        stop_line = config["stop_line"]

        # Define annotation output files.
        count_path = Path("ground_truth.csv")
        event_path = Path("stop_events.csv")

        # Load previously saved annotations.
        counts = load_csv(count_path, COUNT_COLUMNS)
        events = load_csv(event_path, EVENT_COLUMNS)

        # Identify all frames required for queue count annotation.
        sampled_frames = list(
            range(0, total_frames, FRAME_STEP)
        )

        # Find previously annotated frames for the current clip.
        annotated_frames = {
            int(row["frame_idx"])
            for row in counts
            if row["clip_id"] == clip_id
            and 0 <= int(row["frame_idx"]) < total_frames
            and int(row["frame_idx"]) % FRAME_STEP == 0
        }

        # Resume from the first missing annotation.
        frame_idx = next(
            (
                idx
                for idx in sampled_frames
                if idx not in annotated_frames
            ),
            None
        )

        print(f"Clip ID: {clip_id}")
        print(f"Video resolution: {width} x {height}")
        print(f"Frame rate: {fps:.2f} FPS")
        print(f"Total frames: {total_frames}")
        print(f"Required annotations: {len(sampled_frames)}")
        print(f"Completed annotations: {len(annotated_frames)}")

        if frame_idx is None:
            print("All sampled frames have been annotated.")
            print("Starting review from frame 0.")
            frame_idx = 0
        else:
            print(f"Resuming annotation at frame {frame_idx}")

        # Main annotation loop.
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            success, frame = cap.read()

            if not success:
                print(f"Cannot read frame {frame_idx}")
                break

            timestamp = frame_idx / fps

            # Draw the selected lane ROI.
            cv2.polylines(
                frame,
                [polygon],
                True,
                (0, 255, 255),
                2
            )

            # Draw the stop line.
            cv2.line(
                frame,
                tuple(stop_line[0]),
                tuple(stop_line[1]),
                (0, 0, 255),
                2
            )

            # Retrieve the saved count for the current frame.
            saved_count = next(
                (
                    row["stopped_count"]
                    for row in counts
                    if row["clip_id"] == clip_id
                    and int(row["frame_idx"]) == frame_idx
                ),
                "Not labeled"
            )

            # Check whether the current frame requires a count.
            is_sampled = frame_idx % FRAME_STEP == 0

            # Resize the frame for visualization.
            display = cv2.resize(frame, (960, 720))

            # Display frame index and timestamp.
            cv2.putText(
                display,
                f"Frame: {frame_idx} | Time: {timestamp:.2f}s",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display the ground truth annotation.
            if is_sampled:
                count_text = f"Ground Truth: {saved_count}"
                count_color = (0, 255, 0)
            else:
                count_text = "Event annotation only"
                count_color = (0, 255, 255)

            cv2.putText(
                display,
                count_text,
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                count_color,
                2
            )

            # Display annotation progress.
            progress = (
                f"Progress: {len(annotated_frames)}"
                f"/{len(sampled_frames)}"
            )

            cv2.putText(
                display,
                progress,
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Add a separate panel for keyboard instructions.
            display = cv2.copyMakeBorder(
                display,
                0, 75, 0, 0,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0)
            )

            cv2.putText(
                display,
                "n: +10 frames | b: -10 frames | "
                "d: +1 frame | a: -1 frame",
                (15, 748),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                display,
                "0-9: Save count | s: Stop | "
                "m: Resume | q: Quit",
                (15, 778),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            cv2.imshow("Ground Truth Annotation", display)

            key = cv2.waitKey(0) & 0xFF

            # Exit the annotation tool.
            if key == ord("q"):
                break

            # Move forward by one frame.
            elif key == ord("d"):
                frame_idx = min(
                    frame_idx + 1, total_frames - 1
                )

            # Move backward by one frame.
            elif key == ord("a"):
                frame_idx = max(frame_idx - 1, 0)

            # Move forward by 10 frames.
            elif key == ord("n"):
                frame_idx = min(
                    frame_idx + FRAME_STEP,
                    total_frames - 1
                )

            # Move backward by 10 frames.
            elif key == ord("b"):
                frame_idx = max(
                    frame_idx - FRAME_STEP, 0
                )

            # Record or update the stopped vehicle count.
            elif ord("0") <= key <= ord("9"):

                # Prevent count annotations on unsampled frames.
                if not is_sampled:
                    print(
                        "Queue counts can only be recorded "
                        "every 10 frames."
                    )
                    continue

                count = key - ord("0")

                # Remove any previous count for this frame.
                updated_counts = [
                    row for row in counts
                    if not (
                        row["clip_id"] == clip_id
                        and int(row["frame_idx"]) == frame_idx
                    )
                ]

                # Add the new annotation.
                updated_counts.append({
                    "clip_id": clip_id,
                    "frame_idx": frame_idx,
                    "timestamp_s": round(timestamp, 3),
                    "stopped_count": count
                })

                # Keep annotations sorted by clip and frame.
                updated_counts.sort(
                    key=lambda row: (
                        row["clip_id"],
                        int(row["frame_idx"])
                    )
                )

                # Save changes immediately.
                save_csv(
                    count_path,
                    COUNT_COLUMNS,
                    updated_counts
                )

                counts = updated_counts
                annotated_frames.add(frame_idx)

                print(
                    f"Saved frame {frame_idx}: "
                    f"{count} stopped"
                )

                if len(annotated_frames) == len(sampled_frames):
                    print(
                        "All sampled frames have been annotated."
                    )

            # Record the beginning of a stop event.
            elif key == ord("s"):
                vehicle_id = input(
                    "Vehicle ID (e.g. v01): "
                ).strip()

                if not vehicle_id:
                    continue

                # Prevent multiple open events for one vehicle.
                active = any(
                    row["clip_id"] == clip_id
                    and row["manual_vehicle_id"] == vehicle_id
                    and row["resume_frame_idx"] == ""
                    for row in events
                )

                if active:
                    print(
                        "Vehicle already has an open stop event"
                    )
                    continue

                # Create a new stop event.
                events.append({
                    "clip_id": clip_id,
                    "manual_vehicle_id": vehicle_id,
                    "stop_frame_idx": frame_idx,
                    "resume_frame_idx": "",
                    "track_id": ""
                })

                save_csv(
                    event_path,
                    EVENT_COLUMNS,
                    events
                )

                print(
                    f"{vehicle_id} stopped at frame {frame_idx}"
                )

            # Record the end of a stop event.
            elif key == ord("m"):
                vehicle_id = input("Vehicle ID: ").strip()

                if not vehicle_id:
                    continue

                # Find the matching open stop event.
                for event in reversed(events):
                    if (
                        event["clip_id"] == clip_id
                        and event["manual_vehicle_id"] == vehicle_id
                        and event["resume_frame_idx"] == ""
                        and frame_idx > int(event["stop_frame_idx"])
                    ):
                        event["resume_frame_idx"] = frame_idx

                        save_csv(
                            event_path,
                            EVENT_COLUMNS,
                            events
                        )

                        print(
                            f"{vehicle_id} resumed "
                            f"at frame {frame_idx}"
                        )
                        break

                else:
                    print("No matching open stop event")

    finally:
        # Release video resources and close all windows.
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()