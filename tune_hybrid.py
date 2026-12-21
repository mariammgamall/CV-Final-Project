import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid_motion import classify

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from common import load_tracks, load_roi, queue_counts
from common import validate_track_geometry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/tuning")
    args = parser.parse_args()

    roi = load_roi("configs/roi_config_raw.json")

    datasets = [
        ("cam4_dev_001_raw", "tracks.csv",
         "ground_truth.csv", 430),
        ("cam4_dev_002_raw",
         "results/expanded/dev002/tracks.csv",
         "data/expanded/ground_truth.csv", 600),
        ("cam4_dev_003_raw",
         "results/expanded/dev003/tracks.csv",
         "data/expanded/ground_truth.csv", 600)
    ]

    loaded = []

    for clip, track_path, truth_path, frames in datasets:

        tracks = load_tracks(track_path, clip)
        validate_track_geometry(tracks, roi, frames)

        if tracks.empty or tracks.frame_idx.max() != frames - 1:
            raise ValueError(f"Incomplete tracking: {clip}")

        truth = pd.read_csv(truth_path)
        truth = truth[truth.clip_id == clip].copy()

        expected = set(range(0, frames, 10))

        if (
            set(truth.frame_idx) != expected
            or truth.frame_idx.duplicated().any()
        ):
            raise ValueError(f"Invalid annotations: {clip}")

        loaded.append((clip, tracks, truth, frames))

    combinations = list(itertools.product(
        [5, 7],
        [0.3, 0.5, 0.75],
        [0.75, 1.0, 1.5],
        [1, 2]
    ))

    results = []

    for i, (window, t_stop, t_move, move_confirm) in enumerate(
        combinations, 1
    ):

        if t_stop >= t_move:
            continue

        params = {
            "window_size": window,
            "resume_window": 3,
            "t_stop": t_stop,
            "t_move": t_move,
            "stop_confirm": 3,
            "move_confirm": move_confirm,
            "max_gap": 3
        }

        errors = []
        non_empty_errors = []
        row = params.copy()

        for clip, tracks, truth, frames in loaded:

            states = classify(tracks, **params)

            counts = queue_counts(
                tracks, states, roi["roi_polygon"],
                frames, clip
            )

            comparison = truth.merge(
                counts,
                on=["clip_id", "frame_idx"],
                validate="one_to_one"
            )

            error = (
                comparison.queue_count
                - comparison.stopped_count
            ).to_numpy()

            errors.extend(error)

            non_empty_errors.extend(
                error[comparison.stopped_count.to_numpy() > 0]
            )

            row[f"{clip}_mae"] = np.abs(error).mean()

        errors = np.asarray(errors)

        row["evaluated_frames"] = len(errors)
        row["mae"] = np.abs(errors).mean()
        row["rmse"] = np.sqrt(np.mean(errors ** 2))
        row["accuracy_pct"] = 100 * np.mean(errors == 0)

        row["non_empty_mae"] = (
            np.abs(non_empty_errors).mean()
            if non_empty_errors else np.nan
        )

        results.append(row)

        print(
            f"{i}/{len(combinations)} "
            f"MAE={row['mae']:.4f}",
            flush=True
        )

    summary = pd.DataFrame(results).sort_values(
        ["mae", "non_empty_mae", "rmse"]
    ).reset_index(drop=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary.to_csv(out / "parameter_sweep.csv", index=False)

    print("\nTOP 10 CONFIGURATIONS")
    print(summary.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
