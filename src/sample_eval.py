"""Evaluate synthetic fixture only. Nancy owns real ground-truth evaluation."""
import argparse  # Parse command-line arguments for the synthetic evaluation.
from pathlib import Path  # Use Path for the result-file location.
import pandas as pd  # Use pandas for comparison tables.
from common import KEYS,load_roi,load_tracks,validate_states,queue_counts,join_states  # Import shared validation, matching and queue-count helpers.
from two_frame_baseline import run  # Import the two-frame classifier.

def main():  # Define the command-line entry point.
    ap=argparse.ArgumentParser(description=__doc__)  # Create an argument parser from the module description.
    ap.add_argument("--tracks",default="samples/sample_tracks.csv")  # Set the default synthetic tracks CSV.
    ap.add_argument("--truth",default="samples/sample_truth_states.csv")  # Set the default synthetic truth-label CSV.
    ap.add_argument("--roi",default="configs/roi_config.json")  # Set the default ROI configuration.
    ap.add_argument("--thresholds",type=float,nargs="+",default=[.5,1,2,3])  # Accept one or more motion thresholds to compare.
    ap.add_argument("--frame-count",type=int,default=200)  # Set the default number of synthetic frames.
    ap.add_argument("--out",default="samples/synthetic_threshold_sweep.csv")  # Set the default threshold-comparison output CSV.
    args=ap.parse_args()  # Read the command-line arguments.
    tracks=load_tracks(args.tracks)  # Load and validate the synthetic tracking observations.
    if not tracks.clip_id.eq("synthetic_cam4").all():  # Check that every observation belongs to the synthetic fixture.
        raise ValueError("This evaluator is for synthetic fixture only")  # Prevent this evaluator from being used as the real project evaluation.
    truth=validate_states(pd.read_csv(args.truth),allow_truth=True)  # Load and validate truth states without requiring a method column.
    join_states(tracks,truth)  # Check that tracks and truth contain exactly matching observations.
    poly=load_roi(args.roi)["roi_polygon"]  # Load the ROI polygon used for every threshold.
    true_counts=queue_counts(tracks,truth,poly,args.frame_count,"synthetic_cam4").queue_count  # Calculate known synthetic queue counts for each frame.
    rows=[]  # Collect the metrics for each tested threshold.
    for t in args.thresholds:  # Evaluate the baseline separately at each threshold.
        pred=run(tracks,t)  # Generate predicted vehicle states for this threshold.
        m=truth.merge(pred,on=KEYS,suffixes=("_t","_p"),validate="one_to_one")  # Match the predictions to truth using the shared observation keys.
        correct=m.state_t==m.state_p  # Mark observations whose predicted state matches truth exactly.
        known=m.state_p!="unknown"  # Identify predicted states other than unknown.
        per_car=correct.groupby(m.track_id).mean()  # Calculate the all-state accuracy for each synthetic vehicle.
        pc=queue_counts(tracks,pred,poly,args.frame_count,"synthetic_cam4").queue_count  # Calculate the predicted stopped count for each frame.
        rows.append({"threshold_px_per_frame":t,"accuracy_all_unknown_incorrect":correct.mean(),  # Record the threshold and accuracy over all observations.
                     "known_state_accuracy":correct[known].mean(),"unknown_predictions":int((~known).sum()),  # Record known-state accuracy and the number of unknown predictions.
                     **{f"car{c}_accuracy":per_car.get(c,float("nan")) for c in (1,2,3)},  # Include the individual accuracy of the three synthetic cars.
                     "queue_count_mae":(pc-true_counts).abs().mean()})  # Calculate mean absolute error between predicted and true queue counts.
    results=pd.DataFrame(rows)  # Convert the collected evaluation records to a DataFrame.
    out=Path(args.out)  # Convert the output filename to a Path object.
    out.parent.mkdir(parents=True,exist_ok=True)  # Create the output folder if necessary.
    results.to_csv(out,index=False,float_format="%.6f")  # Save numeric results to six decimal places without an index.
    print("SYNTHETIC ONLY\n"+results.to_string(index=False,float_format=lambda x:f"{x:.3f}"))  # Print the result table clearly labeled synthetic only.

if __name__=="__main__":  # Run the evaluator only when executed directly.
    main()  # Start evaluation from the command line.
