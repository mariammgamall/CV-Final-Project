"""Combine the three method previews. Ground truth is shown only on labeled frames."""
import argparse  # Parse command-line arguments for the input clips and output path.
import cv2  # Read, annotate and write videos using OpenCV.
import numpy as np  # Create image arrays and combine the comparison panels.
import pandas as pd  # Read manual ground-truth annotations from CSV.

def main():  # Define the command-line entry point.
    parser = argparse.ArgumentParser(description=__doc__)  # Create the argument parser using the module description.
    parser.add_argument("--two-frame", required=True)  # Require the Two-Frame visualization video path.
    parser.add_argument("--state-machine", required=True)  # Require the State Machine visualization video path.
    parser.add_argument("--motion-trend", required=True)  # Require the Multi-Frame Trend visualization video path.
    parser.add_argument("--truth", required=True)  # Require the manual queue-count ground-truth CSV path.
    parser.add_argument("--out", required=True)  # Require the output comparison video path.
    parser.add_argument("--clip-id", default="cam4_dev_001_raw")  # Select annotations with the specified development clip identifier.
    args = parser.parse_args()  # Read the command-line arguments.
    caps = [cv2.VideoCapture(path) for path in (args.two_frame, args.state_machine, args.motion_trend)]  # Open the three method videos in their intended display order.
    if not all(c.isOpened() for c in caps):  # Check whether all three input videos opened successfully.
        raise ValueError("Could not open every preview")  # Report a missing or unreadable preview.
    meta = [(int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),  # Read each preview’s original width and height.
             int(c.get(cv2.CAP_PROP_FRAME_COUNT)), round(c.get(cv2.CAP_PROP_FPS), 3)) for c in caps]  # Read its frame count and rounded frame rate.
    if len(set(meta)) != 1 or meta[0][3] <= 0:  # Require matching metadata and a positive frame rate.
        raise ValueError("Preview metadata differ")  # Reject incompatible previews to prevent unsynchronized output.
    w, h, total, fps = meta[0]  # Unpack the shared preview dimensions, frame count and FPS.
    gt = pd.read_csv(args.truth)  # Read the manual count annotations.
    gt = gt[gt.clip_id == args.clip_id]  # Keep only ground-truth labels for the selected clip.
    manual_counts = dict(zip(gt.frame_idx, gt.stopped_count))  # Map annotated frame indices to manual stopped-vehicle counts.
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w*2, h*2))  # Create an MP4 writer at twice the input width and height.
    if not writer.isOpened():  # Check that OpenCV opened the output writer.
        raise ValueError("Could not open output writer")  # Report an invalid or inaccessible output video destination.
    try:  # Ensure video resources are released when the rendering loop ends.
        for f in range(total):  # Process every frame index in the synchronized previews.
            decoded = [c.read() for c in caps]  # Decode one frame from each of the three input videos.
            if not all(ok for ok, _ in decoded):  # Check that every preview returned a valid frame.
                raise ValueError(f"Failed to decode all previews at frame {f}")  # Report the frame index if any preview fails to decode.
            panel = np.full((h,w,3),(28,32,37),dtype=np.uint8)  # Create a dark BGR information panel matching the preview dimensions.
            def line(text, x, y, size=.72, color=(240,240,240)):  # Define a helper for placing text on the information panel.
                cv2.putText(panel,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)  # Draw the provided text using the selected position, size and color.
            line("DEVELOPMENT COMPARISON",24,39,.9)  # Display the development comparison heading.
            line(f"Frame {f} / {total-1}  |  {f/fps:.1f} s",24,78)  # Display the current zero-based frame index and elapsed video time.
            line("Manual stopped count",24,130)  # Label the manual stopped-vehicle count field.
            label = str(manual_counts[f]) if f in manual_counts else "Not annotated"  # Show the manual count only if this exact frame is annotated.
            line(label,24,183,1.25,(100,225,255))  # Draw the count or unannotated status in a highlighted color.
            line("Manual labels: every 10 frames",24,221,.62)  # Describe the manual annotation interval used in this development clip.
            line("Two-Frame: 0.75 px/frame (selected on dev)",24,267,.58)  # Display the selected Two-Frame development threshold.
            line("Other methods: supplied parameters",24,298,.62)  # State that the other methods use their supplied parameter settings.
            line("Red: stopped   Green: moving",24,344,.62)  # Explain the stopped and moving bounding-box colors.
            line("Orange: unknown   Gray: outside ROI",24,375,.62)  # Explain the unknown and outside-ROI bounding-box colors.
            line("Preliminary results - not held-out test",24,438,.64,(100,225,255))  # Mark the comparison as preliminary rather than a held-out test.
            frames = [im for _, im in decoded]  # Extract the three decoded preview images from their read results.
            writer.write(np.vstack([np.hstack(frames[:2]),np.hstack([frames[2],panel])]))  # Combine the images and information panel into a 2-by-2 grid and write it.
    finally:  # Release resources even if an error occurs during rendering.
        for c in caps: c.release()  # Close all three input video captures.
        writer.release()  # Close the writer and finalize the output comparison video.

if __name__ == "__main__":  # Run the entry point only when the script is executed directly.
    main()  # Start the synchronized comparison renderer.
