"""Two-frame Euclidean motion baseline, adapted to the fixed ByteTrack tracks."""
import argparse  # Parse command-line arguments.
import math  # Use finite-number checks and Euclidean distance.
from pathlib import Path  # Handle output file paths.
import pandas as pd  # Build the prediction table with pandas.
from common import (KEYS, PRED_COLUMNS, METHOD, load_roi, load_tracks,  # Import shared schemas, method name and input loaders.
                    validate_tracks, validate_track_geometry, queue_counts, single_clip)  # Import shared validation, counting and clip selection helpers.


class TwoFrameRule:  # Store the two-frame classifier for a clip.
    def __init__(self, threshold=1.0):  # Initialize a classifier with a displacement threshold in pixels per frame.
        if not math.isfinite(threshold) or threshold<=0:  # Check that the threshold is finite and strictly positive.
            raise ValueError("threshold must be positive and finite (px/frame)")  # Reject an invalid threshold.
        self.threshold=threshold  # Store the configured motion threshold.
        self.last={}  # Remember the last frame and center for each track ID.
        self.state={}  # Remember the most recent state for each track ID.

    def update(self,track_id,frame_idx,x,y):  # Update one vehicle using its current frame and box center.
        current="unknown"  # Default to unknown until comparable observations exist.
        if track_id in self.last:  # Check whether this track has a previous observation.
            pf,px,py=self.last[track_id]  # Retrieve its previous frame index and center coordinates.
            if frame_idx<=pf:  # Ensure the new observation is later than the saved one.
                raise ValueError("Non-increasing frame indices")  # Reject duplicate or incorrectly ordered observations.
            # Strict two-frame baseline: do not bridge gaps with stale positions.
            if frame_idx==pf+1:  # Compare positions only when the observations are consecutive.
                current="stopped" if math.hypot(x-px,y-py)<self.threshold else "moving"  # Classify displacement below the threshold as stopped; otherwise moving.
        self.last[track_id]=(frame_idx,x,y)  # Save the current frame and coordinates for the next update.
        self.state[track_id]=current  # Save the current motion classification.
        return current  # Return the assigned state.

    def is_stopped(self,track_id):  # Check whether a tracked vehicle is currently classified as stopped.
        return self.state.get(track_id,"unknown")=="stopped"  # Return false for moving, unknown or unseen IDs.


def run(tracks,threshold=1.0):  # Classify all track observations in the input table.
    tracks=validate_tracks(tracks)  # Validate and sort observations by the shared keys.
    rules={}  # Keep separate classifier instances for each clip.
    rows=[]  # Collect prediction records in a list.
    for r in tracks.itertuples(index=False):  # Process each tracking observation in sorted order.
        if r.clip_id not in rules:  # Check whether the current clip needs its own classifier.
            rules[r.clip_id]=TwoFrameRule(threshold)  # Create an independent classifier using the same threshold.
        rule=rules[r.clip_id]  # Select the classifier for this observation's clip.
        state=rule.update(r.track_id,r.frame_idx,r.x,r.y)  # Classify the current vehicle using its track ID and center.
        rows.append((r.clip_id,r.frame_idx,r.track_id,METHOD,state))  # Append the agreed clip, frame, ID, method and state fields.
    # Validate threshold even on an empty file.
    TwoFrameRule(threshold)  # Check the threshold even when no observations were processed.
    return pd.DataFrame(rows,columns=PRED_COLUMNS)  # Return the predictions with the agreed column order.


def main():  # Define the command-line entry point.
    ap=argparse.ArgumentParser(description=__doc__)  # Create the argument parser using the module description.
    ap.add_argument("--tracks",required=True)  # Require the input tracking CSV.
    ap.add_argument("--roi",required=True)  # Require the ROI configuration JSON.
    ap.add_argument("--clip-id",help="Required for legacy CSV; select one clip")  # Allow the caller to select a clip or supply a legacy clip ID.
    ap.add_argument("--frame-count",type=int,required=True,help="All processed frames, including those with zero detections")  # Require the total number of processed frames, including empty frames.
    ap.add_argument("--threshold",type=float,default=1.0,help="px/frame, tune on development clip only")  # Accept a threshold in pixels per frame, defaulting to one.
    ap.add_argument("--out",default="results/predictions_two_frame.csv")  # Set the default prediction output path.
    args=ap.parse_args()  # Read and validate the command-line arguments.
    tracks=load_tracks(args.tracks,args.clip_id)  # Read and filter the tracking CSV.
    clip=single_clip(tracks,args.clip_id)  # Resolve the one clip to be processed.
    roi=load_roi(args.roi)  # Load and validate the ROI configuration.
    validate_track_geometry(tracks,roi,args.frame_count)  # Check box centers and indices against the frame geometry.
    states=run(tracks,args.threshold)  # Run the two-frame classifier on the validated tracks.
    counts=queue_counts(tracks,states,roi["roi_polygon"],args.frame_count,clip)  # Count stopped and unknown vehicles inside the ROI for every frame.
    out=Path(args.out)  # Convert the output path into a Path object.
    out.parent.mkdir(parents=True,exist_ok=True)  # Create the output folder if needed.
    states.to_csv(out,index=False)  # Write the prediction CSV without a pandas index.
    counts.to_csv(out.with_name("queue_counts_two_frame.csv"),index=False)  # Write the queue-count CSV beside the predictions.
    print(f"Saved {out} and queue_counts_two_frame.csv ({len(states)} observations, {len(counts)} frames)")  # Report the saved outputs and the numbers of observations and frames.


if __name__=="__main__":  # Run the CLI only when this file is executed directly.
    main()  # Start command-line processing.
