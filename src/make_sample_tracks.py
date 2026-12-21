"""Generate deterministic SYNTHETIC tracks and truth, not YOLO/ByteTrack output."""
import argparse  # Parse command-line arguments.
from pathlib import Path  # Use Path objects for output folders and files.
import numpy as np  # Use NumPy for vectors and reproducible noise.
import pandas as pd  # Use pandas to build and save CSV tables.
from common import KEYS, TRACK_COLUMNS, load_roi  # Import the shared schemas and ROI loader.

CLIP="synthetic_cam4"  # Label this fixture as a synthetic clip, not recorded tracking data.

def generate(roi,frames=200):  # Generate artificial trajectories and their known states.
    if frames<=0:  # Require at least one synthetic frame.
        raise ValueError("frames must be positive")  # Reject an invalid number of frames.
    up,down=np.asarray(roi["lane_direction"]["points"],dtype=float)  # Read the upstream and downstream lane-direction endpoints.
    unit=(down-up)/np.linalg.norm(down-up)  # Normalize the lane direction for distance-to-position conversion.
    rng=np.random.default_rng(0)  # Create a seeded random generator for reproducible jitter.
    def car1(t):  # Define the first artificial car's distance and stop state.
        return (22.0,True) if t<120 else (22.0-3*(t-120),False)  # Keep car 1 still for 120 frames, then move it toward downstream.
    def car2(t):  # Define the second artificial car's distance and stop state.
        if t<46: return 200.0-3*t,False  # Move car 2 toward the stop point during its first phase.
        if t<135: return 62.0,True  # Hold car 2 stationary until frame 135.
        return 62.0-3*(t-135),False  # Move car 2 downstream again after its waiting phase.
    def car3(t):  # Define the continuously creeping third car.
        return 300.0-.8*t,False  # Reduce its distance by 0.8 pixels per frame and mark it moving.
    rows,truth=[],[]  # Collect track observations and their corresponding known states.
    for t in range(frames):  # Generate observations for each requested frame.
        for tid,fn in ((1,car1),(2,car2),(3,car3)):  # Visit the three artificial vehicle models with fixed IDs.
            s,stopped=fn(t)  # Get the vehicle's signed lane distance and true stop state.
            if s< -40: continue  # Skip vehicles that have moved sufficiently beyond the downstream point.
            x,y=down-unit*s+rng.normal(0,.35,2)  # Convert the lane distance to an image center and add Gaussian jitter.
            if not (0<=x<roi["frame_width"] and 0<=y<roi["frame_height"]): continue  # Skip centers that are outside the original image.
            rows.append((CLIP,t,tid,round(x,2),round(y,2),34,17))  # Store clip, frame, ID, rounded center and fixed box dimensions.
            truth.append((CLIP,t,tid,"stopped" if stopped else "moving"))  # Store the corresponding synthetic stopped or moving label.
    return pd.DataFrame(rows,columns=TRACK_COLUMNS),pd.DataFrame(truth,columns=KEYS+["state"])  # Return tracking and state tables using the shared schemas.

def main():  # Define the command-line entry point.
    ap=argparse.ArgumentParser(description=__doc__)  # Build the parser using the file's description.
    ap.add_argument("--roi",default="configs/roi_config.json")  # Set the default ROI configuration path.
    ap.add_argument("--out_dir","--out-dir",dest="out_dir",default="samples")  # Accept either spelling of the output-directory option.
    ap.add_argument("--frames",type=int,default=200)  # Set the default synthetic clip length to 200 frames.
    args=ap.parse_args()  # Read command-line arguments.
    tracks,truth=generate(load_roi(args.roi),args.frames)  # Load the ROI and generate tracks with known states.
    out=Path(args.out_dir)  # Convert the output-folder argument to a Path object.
    out.mkdir(parents=True,exist_ok=True)  # Create the output folder if needed.
    tracks.to_csv(out/"sample_tracks.csv",index=False)  # Save synthetic tracking observations without an extra index.
    truth.to_csv(out/"sample_truth_states.csv",index=False)  # Save synthetic truth labels without an extra index.
    print("Wrote SYNTHETIC tracks and truth")  # Clearly identify the generated files as synthetic.

if __name__=="__main__":  # Run the CLI only when executed directly.
    main()  # Start synthetic data generation.
