"""Draw shared tracks and one method's predictions on matching video coordinates."""
import argparse  # Parse visualization options from the command line.
import os  # Replace the temporary video file with the final output.
from pathlib import Path  # Resolve, validate and construct file paths.
import cv2  # Use OpenCV for reading, drawing and writing video.
import numpy as np  # Use NumPy for geometry arrays and numeric checks.
from common import (load_roi,load_tracks,load_states,join_states,in_roi,  # Import shared loaders, state matching and ROI tests.
                    single_clip,validate_track_geometry,queue_counts)  # Import clip selection, frame validation and queue counting.

RED,GREEN,GRAY=(0,0,255),(0,200,0),(150,150,150)  # Define BGR colors for stopped, moving and outside-ROI vehicles.
YELLOW,WHITE,AMBER=(0,255,255),(255,255,255),(0,170,255)  # Define BGR colors for the ROI, labels and unknown states.


def render_geometry(img,roi):  # Draw the configured lane geometry on a frame.
    poly=np.asarray(roi["roi_polygon"],dtype=np.int32)  # Convert original ROI vertices to OpenCV integer coordinates.
    overlay=img.copy()  # Copy the image to create a transparent-fill overlay.
    cv2.fillPoly(overlay,[poly],YELLOW)  # Fill the polygon with yellow on its overlay.
    img=cv2.addWeighted(overlay,.15,img,.85,0)  # Blend the overlay with the original image at 15 percent opacity.
    cv2.polylines(img,[poly],True,YELLOW,2)  # Draw the closed yellow ROI boundary.
    cv2.line(img,*(tuple(p) for p in roi["stop_line"]),RED,2)  # Draw the red stop line using its two endpoints.
    cv2.arrowedLine(img,*(tuple(p) for p in roi["lane_direction"]["points"]),(255,128,0),2,tipLength=.05)  # Draw the lane-direction arrow from upstream to downstream.
    return img  # Return the frame with geometry drawn.


def main():  # Define the visualization command-line entry point.
    ap=argparse.ArgumentParser(description=__doc__)  # Create the argument parser using the module description.
    ap.add_argument("--video",required=True)  # Require the input video file.
    ap.add_argument("--tracks",required=True)  # Require the shared tracking CSV.
    ap.add_argument("--states",required=True)  # Require the selected method's prediction CSV.
    ap.add_argument("--roi",required=True)  # Require the ROI configuration JSON.
    ap.add_argument("--clip-id")  # Accept a clip ID for selecting one clip.
    ap.add_argument("--method",help="Choose one method; also required for legacy states without method")  # Allow explicit method selection or a legacy method identifier.
    ap.add_argument("--out",default="results/queue_demo.mp4")  # Set the default video output path.
    ap.add_argument("--title",default="")  # Accept an optional display title.
    ap.add_argument("--max_frames","--max-frames",dest="max_frames",type=int)  # Accept a limit on the number of frames to render.
    ap.add_argument("--synthetic",action="store_true",help="Watermark synthetic tracks; never treat as real detections")  # Allow explicit marking of synthetic trajectories.
    args=ap.parse_args()  # Read the supplied command-line arguments.
    if args.max_frames is not None and args.max_frames<=0:  # Check the optional frame limit for invalid values.
        ap.error("--max-frames must be positive")  # Reject a zero or negative frame limit.
    if Path(args.video).resolve()==Path(args.out).resolve():  # Check whether the input and output resolve to the same filename.
        ap.error("Output must not overwrite input video")  # Prevent accidental overwriting of the original video.
    roi=load_roi(args.roi)  # Load and validate the ROI geometry.
    tracks=load_tracks(args.tracks,args.clip_id)  # Load and validate the selected tracking observations.
    clip=single_clip(tracks,args.clip_id)  # Ensure the renderer is processing a single clip.
    states=load_states(args.states,clip,args.method)  # Load predictions for the selected clip and method.
    if clip.startswith("synthetic") and not args.synthetic:  # Detect synthetic tracks without explicit synthetic mode.
        ap.error("Synthetic clip requires --synthetic")  # Require the synthetic watermark option for synthetic clips.
    by_frame={f:g for f,g in join_states(tracks,states).groupby("frame_idx")}  # Join tracks and states and group observations by frame.
    cap=cv2.VideoCapture(args.video)  # Open the original video for reading.
    writer=None  # Initialize the video writer reference for safe cleanup.
    temp=None  # Initialize the temporary output-path reference.
    frame_idx=0  # Start counting the decoded frames from zero.
    try:  # Protect video resources with a cleanup block.
        if not cap.isOpened():  # Check whether the input video opened successfully.
            raise ValueError(f"Cannot open video: {args.video}")  # Report an inaccessible or invalid input video.
        fps=cap.get(cv2.CAP_PROP_FPS)  # Read the video frame rate.
        w,h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # Read the video width and height.
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Read the reported number of frames.
        if not np.isfinite(fps) or fps<=0 or total<=0:  # Validate the frame rate and frame count.
            raise ValueError("Invalid video FPS/frame count")  # Reject invalid video timing metadata.
        if (w,h)!=(roi["frame_width"],roi["frame_height"]):  # Compare original video dimensions with the ROI configuration.
            raise ValueError("ROI frame size does not match video")  # Reject mismatched coordinate systems.
        validate_track_geometry(tracks,roi,total)  # Validate box centers and track frame indices against the video.
        limit=min(total,args.max_frames) if args.max_frames is not None else total  # Choose the total frame count or a smaller requested preview limit.
        counts=queue_counts(tracks,states,roi["roi_polygon"],total,clip).set_index("frame_idx")  # Precompute per-frame queued and unknown counts using one shared function.
        output=Path(args.out)  # Convert the output filename to a Path object.
        output.parent.mkdir(parents=True,exist_ok=True)  # Create the output directory if necessary.
        if output.suffix.lower()!=".mp4":  # Require the MP4 file extension.
            raise ValueError("Output extension must be .mp4")  # Reject unsupported output extensions.
        temp=output.with_name(output.stem+".partial.mp4")  # Create a temporary filename beside the final output.
        writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))  # Open an MP4 writer using the source FPS and frame dimensions.
        if not writer.isOpened():  # Check whether the output writer was opened successfully.
            raise ValueError("Cannot open MP4 video writer")  # Report a failure to initialize the MP4 writer.
        method=args.method or (str(states.method.iloc[0]) if len(states) else "method")  # Choose the selected method or the method name from predictions.
        while frame_idx<limit:  # Render frames up to the requested limit.
            ok,img=cap.read()  # Decode the next video frame.
            if not ok:  # Check whether the frame was read successfully.
                raise ValueError(f"Video decode failed at frame {frame_idx}")  # Report the exact frame index if decoding fails.
            img=render_geometry(img,roi)  # Draw the ROI, stop line and lane arrow.
            if frame_idx in by_frame:  # Check whether tracking observations exist for this frame.
                for r in by_frame[frame_idx].itertuples(index=False):  # Iterate through every tracked vehicle in the current frame.
                    inside=in_roi(r.x,r.y,roi["roi_polygon"])  # Test whether the vehicle's box center is inside the ROI.
                    color=GRAY if not inside else {"stopped":RED,"moving":GREEN,"unknown":AMBER}[r.state]  # Select gray outside the ROI or the color of its predicted state.
                    x1,y1=max(0,int(r.x-r.w/2)),max(0,int(r.y-r.h/2))  # Compute the clipped upper-left bounding-box coordinates.
                    x2,y2=min(w-1,int(r.x+r.w/2)),min(h-1,int(r.y+r.h/2))  # Compute the clipped lower-right bounding-box coordinates.
                    cv2.rectangle(img,(x1,y1),(x2,y2),color,2)  # Draw the vehicle bounding box using the chosen state color.
                    cv2.circle(img,(int(round(r.x)),int(round(r.y))),2,color,-1)  # Mark the rounded bounding-box center with a filled circle.
                    label=f"ID {r.track_id} {r.state}"  # Create a label containing the track ID and predicted state.
                    (tw,th),bl=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.42,1)  # Measure the label's text size and baseline.
                    lx=max(0,min(x1,w-tw-5))  # Keep the label's horizontal position inside the frame.
                    ly=max(14,y1-5)  # Keep its text baseline above the top image boundary.
                    cv2.rectangle(img,(lx,max(0,ly-th-3)),(min(w-1,lx+tw+4),min(h-1,ly+bl+2)),(0,0,0),-1)  # Draw a dark rectangular background for readable label text.
                    cv2.putText(img,label,(lx+2,ly),cv2.FONT_HERSHEY_SIMPLEX,.42,WHITE,1,cv2.LINE_AA)  # Draw the ID and state label in white.
            q,u=counts.loc[frame_idx,["queue_count","unknown_count"]]  # Retrieve this frame's stopped and unknown counts.
            cv2.rectangle(img,(0,0),(w,51),(0,0,0),-1)  # Draw the black header panel across the top.
            cv2.putText(img,f"{args.title or method} | Queue: {q} | Unknown in ROI: {u}",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.60,WHITE,1,cv2.LINE_AA)  # Display the method/title and the two queue-related counts.
            mode="SYNTHETIC TRACKS - NOT YOLO/ByteTrack" if args.synthetic else f"Clip: {clip}"  # Choose a synthetic warning or the actual clip identifier.
            cv2.putText(img,f"{mode} | Frame {frame_idx} | {frame_idx/fps:.1f}s",(8,42),cv2.FONT_HERSHEY_SIMPLEX,.49,AMBER if args.synthetic else WHITE,1,cv2.LINE_AA)  # Display the mode, frame number and timestamp; tint synthetic text amber.
            writer.write(img)  # Write the annotated frame to the temporary video.
            frame_idx+=1  # Advance the frame index.
        writer.release()  # Finish encoding and release the writer.
        writer=None  # Clear the writer reference after releasing it.
        check=cv2.VideoCapture(str(temp))  # Reopen the temporary MP4 to verify its frame count.
        good=check.isOpened() and int(check.get(cv2.CAP_PROP_FRAME_COUNT))==limit  # Check whether the video can be opened with the expected frame count.
        check.release()  # Release the verification capture.
        if not good:  # Check whether output verification failed.
            raise ValueError("Output MP4 could not be verified")  # Reject an output video that cannot be verified.
        os.replace(temp,output)  # Replace the final output file only after successful verification.
        print(f"Saved {output} ({frame_idx} frames)")  # Report the saved video and the number of rendered frames.
    finally:  # Release resources whether rendering succeeds or fails.
        cap.release()  # Release the source video capture.
        if writer is not None:  # Check whether the writer still needs cleanup.
            writer.release()  # Release the writer after an interrupted operation.
        if temp is not None and temp.exists():  # Check whether an unfinished temporary video remains.
            temp.unlink()  # Delete the temporary file if it still exists.

if __name__=="__main__":  # Run visualization only when this script is executed directly.
    main()  # Start the command-line visualization process.
