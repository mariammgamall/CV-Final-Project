"""Independent development-only comparison using the team's unchanged inputs.
Place this file in review_tools/ and run from the project root.
"""
import argparse  # Parse command-line options for input and output files.
import sys  # Access the Python module search path.
from pathlib import Path  # Handle file and directory paths.

import pandas as pd  # Read, merge and export tabular CSV data.
import numpy as np  # Use numeric operations to validate finite integer values.

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # Add the repository src directory to the module search path.
from common import (KEYS, load_tracks, load_states, load_roi, validate_track_geometry,  # Import shared loaders and geometry validation helpers.
                    queue_counts, in_roi, join_states)  # Import shared queue counting, ROI membership and matching helpers.
from two_frame_baseline import run  # Import the existing Two-Frame classifier.

GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]  # Define the candidate motion thresholds in pixels per frame.

def main():  # Define the command-line entry point.
    p = argparse.ArgumentParser(description=__doc__)  # Create the argument parser using the module description.
    p.add_argument("--tracks", required=True)  # Require the shared tracking CSV path.
    p.add_argument("--roi", required=True)  # Require the raw ROI configuration path.
    p.add_argument("--truth", required=True)  # Require the manually annotated queue-count CSV path.
    p.add_argument("--state-machine", required=True)  # Require the State Machine prediction CSV path.
    p.add_argument("--motion-trend", required=True)  # Require the Multi-Frame Trend prediction CSV path.
    p.add_argument("--clip-id", default="cam4_dev_001_raw")  # Select the development clip by its agreed identifier.
    p.add_argument("--frame-count", type=int, default=430)  # Set the full number of frames, including frames without detections.
    p.add_argument("--out", default="results")  # Set the default output folder for development results.
    a = p.parse_args()  # Read the supplied command-line parameters.
    out = Path(a.out)  # Convert the destination to a Path object.
    out.mkdir(parents=True, exist_ok=True)  # Create the output directory if it does not already exist.
    tracks = load_tracks(a.tracks, a.clip_id)  # Load and validate tracks for the selected clip.
    roi = load_roi(a.roi)  # Load and validate the lane ROI configuration.
    validate_track_geometry(tracks, roi, a.frame_count)  # Check track centers and frame indices against the clip geometry.
    poly = roi["roi_polygon"]  # Extract the polygon used to identify vehicles in the counting region.
    truth = pd.read_csv(a.truth)  # Read the manual ground-truth counts.
    truth = truth.loc[truth.clip_id == a.clip_id].copy()  # Keep annotations belonging to the selected development clip.
    if truth.empty or truth.duplicated(["clip_id", "frame_idx"]).any():  # Reject empty annotations or duplicate clip/frame labels.
        raise ValueError("Empty or duplicate manual count labels")  # Report invalid manual count labels instead of continuing.
    for col in ["frame_idx", "stopped_count"]:  # Validate both frame indices and stopped-vehicle counts.
        v = pd.to_numeric(truth[col], errors="raise")  # Convert each column to numbers, rejecting nonnumeric entries.
        if not np.isfinite(v).all() or (v < 0).any() or (v % 1 != 0).any():  # Require finite, nonnegative whole-number values.
            raise ValueError(f"Invalid {col}")  # Identify the invalid column in the error message.
        truth[col] = v.astype(int)  # Store the validated values as integers.
    if (truth.frame_idx >= a.frame_count).any():  # Check whether any labeled frame lies outside the processed clip.
        raise ValueError("Ground truth frame outside clip")  # Reject an out-of-range annotation.
    truth = truth.sort_values("frame_idx")  # Sort annotated frames chronologically.
    def score(q):  # Define the metric calculation for a predicted queue-count table.
        matched = truth.merge(q, on=["clip_id", "frame_idx"], validate="one_to_one")  # Match predictions to manual counts using unique clip/frame keys.
        if len(matched) != len(truth):  # Verify that every labeled frame has a prediction.
            raise ValueError("Missing queue counts on annotated frames")  # Reject missing predicted counts rather than silently dropping labels.
        e = matched.queue_count - matched.stopped_count  # Compute signed error: predicted count minus manual count.
        return dict(labeled_frames=len(e), queue_count_mae=abs(e).mean(),  # Return the number of evaluated frames and mean absolute count error.
                    exact_count_frames=int((e == 0).sum()),  # Count frames where the predicted and manual counts are equal.
                    overcount_frames=int((e > 0).sum()), undercount_frames=int((e < 0).sum()))  # Count frames with overestimates and underestimates separately.
    def counts(pred):  # Define a helper that converts vehicle motion states into queue counts.
        return queue_counts(tracks, pred, poly, a.frame_count, a.clip_id)  # Use the same tracks, polygon and complete frame range for every method.
    sweep = []  # Initialize a list for threshold-sweep results.
    for th in GRID:  # Test each candidate threshold on the development data.
        sweep.append(dict(threshold_px_per_frame=th, **score(counts(run(tracks, th)))))  # Run the baseline, count stopped vehicles, score predictions and save metrics.
    sweep = pd.DataFrame(sweep)  # Convert all candidate metrics into a table.
    sweep.to_csv(out / "two_frame_dev_threshold_sweep.csv", index=False)  # Export the development threshold-sensitivity results without an extra index.
    # Select only on development MAE. For a tie, choose closest to the original 1.0.
    selected = min(sweep.to_dict("records"),  # Select the candidate with the smallest ranking key.
                   key=lambda r: (r["queue_count_mae"], abs(r["threshold_px_per_frame"] - 1), r["threshold_px_per_frame"]))  # Rank by MAE, then distance from 1.0, then the smaller threshold.
    th = selected["threshold_px_per_frame"]  # Extract the chosen development threshold.
    pred = run(tracks, th)  # Classify all shared track observations using the chosen threshold.
    pred.to_csv(out / "predictions_two_frame.csv", index=False)  # Save the selected Two-Frame motion-state predictions.
    preds = {"two_frame": pred,  # Start the method-to-prediction mapping with the Two-Frame results.
             "state_machine": load_states(a.state_machine, a.clip_id, "state_machine"),  # Load the supplied State Machine predictions for the same clip.
             "multi_frame_trend": load_states(a.motion_trend, a.clip_id, "multi_frame_trend")}  # Load the supplied Multi-Frame Trend predictions for the same clip.
    comparison = truth.copy()  # Start the frame-by-frame comparison with the manual annotations.
    summary = []  # Initialize a list to store the metrics for each method.
    for method, pred in preds.items():  # Process each of the three motion-classification methods.
        q = counts(pred)  # Calculate stopped and unknown counts for every frame.
        q.to_csv(out / f"queue_counts_{method}.csv", index=False)  # Export this method’s complete per-frame queue count table.
        comparison = comparison.merge(  # Add the method’s counts to the labeled-frame comparison table.
            q.rename(columns={"queue_count": method, "unknown_count": method + "_unknown"}),  # Use method-specific column names to avoid ambiguous counts.
            on=["clip_id", "frame_idx"], validate="one_to_one")  # Join on clip and frame using one-to-one matching.
        summary.append(dict(method=method, **score(q),  # Record the method name and its queue-count evaluation metrics.
                            notes=f"threshold={th:g} px/frame (development-selected)" if method == "two_frame" else "supplied settings; not retuned"))  # Identify the development-selected threshold or the supplied unchanged settings.
    # Optional naive baseline counts all tracked vehicles inside the same ROI.
    inside = tracks.loc[[in_roi(x,y,poly) for x,y in zip(tracks.x,tracks.y)]]  # Keep only observations whose bounding-box centers lie inside the ROI.
    naive = inside.groupby("frame_idx").size().reindex(range(a.frame_count),fill_value=0).rename("queue_count").reset_index()  # Count all ROI observations per frame and fill missing frames with zero.
    naive.insert(0,"clip_id",a.clip_id)  # Add the clip identifier to the naive count table.
    comparison = comparison.merge(naive.rename(columns={"queue_count":"count_all_roi"}),on=["clip_id","frame_idx"],validate="one_to_one")  # Join naive baseline counts to the manually labeled frame comparison.
    summary.append(dict(method="count_all_roi", **score(naive),notes="optional naive baseline; no motion classification"))  # Record naive baseline metrics as an additional reference.
    pd.DataFrame(summary).to_csv(out / "development_comparison.csv", index=False)  # Export the summary metrics for the development comparison.
    comparison.to_csv(out / "development_labeled_frame_comparison.csv", index=False)  # Export the results for each annotated frame.
    print(f"Selected Two-Frame threshold: {th:g} px/frame (development only)")  # Print the selected threshold, explicitly identifying it as development-only.
    print(pd.DataFrame(summary).to_string(index=False))  # Print the summary table without its DataFrame index.

if __name__ == "__main__":  # Run the entry point only when this script is executed directly.
    main()  # Start the development evaluation.
