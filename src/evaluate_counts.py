"""Evaluate predicted vehicle queue counts against manual ground truth."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["clip_id", "frame_idx"]


def validate_counts(df, count_column):
    """Validate required columns and count values."""

    required = KEYS + [count_column]

    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    if df.empty:
        raise ValueError("Input file is empty")

    if df[required].isnull().any().any():
        raise ValueError("Missing values found in required columns")

    if df["clip_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty clip IDs are not allowed")

    for column in ["frame_idx", count_column]:
        values = pd.to_numeric(df[column], errors="raise")

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values % 1 != 0).any()
        ):
            raise ValueError(f"Invalid values in {column}")

        df[column] = values.astype(int)

    if df.duplicated(KEYS).any():
        raise ValueError("Duplicate clip and frame combinations")

    return df


def evaluate_counts(ground_truth, predictions):
    """Compare predictions at manually annotated frames."""

    ground_truth = validate_counts(
        ground_truth.copy(), "stopped_count"
    )

    predictions = validate_counts(
        predictions.copy(), "queue_count"
    )

    # Match predictions to annotated frames only.
    comparison = ground_truth.merge(
        predictions,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    missing = comparison["queue_count"].isna()

    if missing.any():
        raise ValueError(
            f"Missing predictions for {missing.sum()} annotated frames. "
            "Check clip IDs and frame indices."
        )

    # Calculate frame-level errors.
    comparison["error"] = (
        comparison["queue_count"]
        - comparison["stopped_count"]
    )

    comparison["absolute_error"] = comparison["error"].abs()

    # Calculate evaluation metrics.
    metrics = {
        "evaluated_frames": len(comparison),
        "mae": comparison["absolute_error"].mean(),
        "rmse": np.sqrt((comparison["error"] ** 2).mean()),
        "exact_count_accuracy_pct": (
            comparison["error"].eq(0).mean() * 100
        ),
        "overestimated_frames": int(
            comparison["error"].gt(0).sum()
        ),
        "underestimated_frames": int(
            comparison["error"].lt(0).sum()
        )
    }

    return comparison, metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate vehicle queue count predictions"
    )

    parser.add_argument(
        "--ground-truth",
        default="ground_truth.csv"
    )

    parser.add_argument("--counts", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--out-dir", default="results")

    args = parser.parse_args()

    ground_truth = pd.read_csv(
        args.ground_truth, dtype={"clip_id": str}
    )

    predictions = pd.read_csv(
        args.counts, dtype={"clip_id": str}
    )

    # Check that both input files contain clip identifiers.
    if "clip_id" not in ground_truth.columns:
        raise ValueError("Missing clip_id in ground truth")

    if "clip_id" not in predictions.columns:
        raise ValueError("Missing clip_id in predictions")

    # Evaluate one clip at a time.
    ground_truth = ground_truth[
        ground_truth["clip_id"] == args.clip_id
    ].copy()

    predictions = predictions[
        predictions["clip_id"] == args.clip_id
    ].copy()

    if ground_truth.empty:
        raise ValueError(f"No ground truth for clip: {args.clip_id}")

    if predictions.empty:
        raise ValueError(f"No predictions for clip: {args.clip_id}")

    comparison, metrics = evaluate_counts(
        ground_truth, predictions
    )

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save detailed frame-level comparison.
    comparison.to_csv(
        output_dir / f"count_comparison_{args.method}_{args.clip_id}.csv",
        index=False
    )

    # Save summary metrics.
    summary = pd.DataFrame([
        {
            "method": args.method,
            "clip_id": args.clip_id,
            **metrics
        }
    ])

    summary.to_csv(
        output_dir / f"count_metrics_{args.method}_{args.clip_id}.csv",
        index=False
    )

    print(f"\nMethod: {args.method}")
    print(f"Clip ID: {args.clip_id}")
    print(f"Evaluated frames: {metrics['evaluated_frames']}")
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(
        f"Exact count accuracy: "
        f"{metrics['exact_count_accuracy_pct']:.2f}%"
    )
    print(
        f"Overestimated frames: "
        f"{metrics['overestimated_frames']}"
    )
    print(
        f"Underestimated frames: "
        f"{metrics['underestimated_frames']}"
    )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()