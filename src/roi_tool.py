"""
roi_tool.py
-----------
Pick the counting ROI, the stop line and the lane direction on one video frame
and save them to roi_config.json.

Usage:
    python src/roi_tool.py --video cam4_dev_001.mp4 --out configs/roi_config.json
    python src/roi_tool.py --video cam4_dev_001.mp4 --frame 150

Steps (the message bar at the top tells you which one you are on):
    1. Left click the corners of the ROI polygon inside ONE lane, before the stop line.
       Press n when the polygon is done (at least 3 points).
    2. Click 2 points: the two ends of the stop line.
    3. Click 2 points for the lane direction: first a point far from the stop line
       (upstream), then a point close to the stop line (downstream).
       The arrow shows the direction cars are driving.
    4. Press s to save.

Keys:  n finish polygon | u undo last point | r reset | s save | q or ESC quit
"""

import argparse  # Parse the ROI tool's command-line arguments.
import json  # Save the selected geometry as JSON.
import math  # Calculate lengths and validate numeric zoom values.
import os  # Create folders and manipulate output paths.
import sys  # Exit with an explanatory message if video loading fails.

import cv2  # Use OpenCV for mouse input, image display and drawing.
import numpy as np  # Use NumPy for coordinate arrays.
from common import validate_roi  # Import the shared ROI geometry validator.

ROI_COLOR = (0, 255, 255)     # yellow
LINE_COLOR = (0, 0, 255)      # red
DIR_COLOR = (255, 128, 0)     # blue-ish
POINT_COLOR = (255, 0, 0)  # Set the BGR color of ROI vertex markers to blue.

WINDOW = "ROI Tool"  # Name the OpenCV display window.


class ROITool:  # Define the interactive lane geometry editor.
    def __init__(self, frame, display_scale):  # Initialize the editor with a frame and display scale.
        self.frame = frame  # Keep the original video frame for coordinate reference.
        if not math.isfinite(display_scale) or display_scale <= 0:  # Require a finite positive display scale.
            raise ValueError("Display scale must be positive")  # Stop if the display scale is invalid.
        self.scale = display_scale  # Remember the requested scale.
        h, w = frame.shape[:2]  # Read the original image height and width.
        self.display_size = (max(1, round(w * display_scale)), max(1, round(h * display_scale)))  # Calculate the scaled display dimensions, each at least one pixel.
        self.roi = []             # points, original frame coordinates
        self.stop_line = []       # max 2 points
        self.direction = []       # max 2 points (upstream -> downstream)
        self.roi_done = False  # Track whether polygon selection has been completed.
        self.message = ""  # Initialize the on-screen instruction message.
        self.update_message()  # Set the first instruction for the user.

    # ---------- mouse ----------
    def on_mouse(self, event, x, y, flags, param):  # Handle mouse events in the displayed video frame.
        if event != cv2.EVENT_LBUTTONDOWN:  # Ignore events other than a left-button click.
            return  # Return without changing the selected geometry.
        h, w = self.frame.shape[:2]  # Read the dimensions of the original frame.
        dw, dh = self.display_size  # Read the actual dimensions of the displayed frame.
        p = [min(w-1, max(0, round(x*w/dw))), min(h-1, max(0, round(y*h/dh)))]  # Map the click back to original pixels and clamp it to the frame.
        if not self.roi_done:  # Check whether the user is still defining the ROI polygon.
            self.roi.append(p)  # Append the selected polygon vertex.
        elif len(self.stop_line) < 2:  # If the polygon is complete, check if a stop-line point is needed.
            self.stop_line.append(p)  # Append one stop-line endpoint.
        elif len(self.direction) < 2:  # Otherwise check if a lane-direction point is still needed.
            self.direction.append(p)  # Append one direction point.
        self.update_message()  # Refresh the instruction for the next action.

    def update_message(self):  # Update the displayed message according to the current editing stage.
        if not self.roi_done:  # Check whether polygon selection is still open.
            self.message = f"ROI points: {len(self.roi)}  (press n when done, min 3)"  # Show the number of selected points and the completion key.
        elif len(self.stop_line) < 2:  # Check whether fewer than two stop-line endpoints exist.
            self.message = f"Stop line: click point {len(self.stop_line) + 1}/2"  # Prompt for the next stop-line endpoint.
        elif len(self.direction) < 2:  # Check whether fewer than two lane-direction points exist.
            names = ["UPSTREAM point (far from stop line)", "DOWNSTREAM point (near stop line)"]  # Describe the required order of the two direction points.
            self.message = f"Lane direction: click {names[len(self.direction)]}"  # Prompt for the appropriate upstream or downstream point.
        else:  # Handle the state in which all selections are complete.
            self.message = "All set. Press s to save, r to restart"  # Prompt the user to save or restart.

    # ---------- keyboard actions ----------
    def finish_roi(self):  # Finalize selection of the ROI polygon.
        if len(self.roi) < 3:  # Require at least three polygon vertices.
            self.message = "Need at least 3 ROI points first"  # Tell the user why the polygon cannot be completed.
            return  # Leave the polygon open for editing.
        self.roi_done = True  # Mark the ROI polygon as complete.
        self.update_message()  # Prompt the user for the stop line.

    def undo(self):  # Undo the most recent geometry-selection action.
        if self.direction:  # Check whether any direction points were selected.
            self.direction.pop()  # Remove the last direction point first.
        elif self.stop_line:  # Otherwise check for stop-line points.
            self.stop_line.pop()  # Remove the last stop-line endpoint.
        elif self.roi_done:  # Check whether the polygon was finalized.
            self.roi_done = False  # Reopen the polygon rather than removing a point immediately.
        elif self.roi:  # If the polygon is open and contains points, remove its last point.
            self.roi.pop()  # Delete the most recently selected polygon vertex.
        self.update_message()  # Refresh the instruction after undoing the action.

    def reset(self):  # Reset all geometry selections.
        self.roi, self.stop_line, self.direction = [], [], []  # Clear polygon, line and direction point lists.
        self.roi_done = False  # Mark the polygon as not yet complete.
        self.update_message()  # Restore the initial user instruction.

    def is_complete(self):  # Check whether all required selections are present.
        return self.roi_done and len(self.stop_line) == 2 and len(self.direction) == 2  # Require a completed polygon, two line endpoints and two direction points.

    # ---------- drawing ----------
    def _disp(self, pts):  # Convert original-image coordinates to display coordinates.
        h, w = self.frame.shape[:2]  # Read the original frame dimensions.
        dw, dh = self.display_size  # Read the display dimensions.
        return np.array([[round(p[0] * dw/w), round(p[1] * dh/h)] for p in pts],  # Scale every selected coordinate pair to the display.
                        dtype=np.int32)  # Use integer pixel arrays for OpenCV drawing.

    def render(self):  # Draw the current geometry and instruction message.
        h, w = self.frame.shape[:2]  # Read the original frame height and width.
        img = cv2.resize(self.frame, self.display_size)  # Resize the source frame to the editor's display size.

        if self.roi_done:  # Shade the polygon only after it has been completed.
            overlay = img.copy()  # Create a copy for the translucent ROI fill.
            cv2.fillPoly(overlay, [self._disp(self.roi)], ROI_COLOR)  # Paint the selected polygon on the overlay.
            img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)  # Blend the fill with the original displayed image.
        if len(self.roi) >= 2:  # Draw polygon edges when at least two vertices exist.
            cv2.polylines(img, [self._disp(self.roi)], self.roi_done, ROI_COLOR, 2)  # Use a closed outline only when the ROI is complete.
        for p in self._disp(self.roi):  # Visit every displayed ROI vertex.
            cv2.circle(img, tuple(int(v) for v in p), 4, POINT_COLOR, -1)  # Draw a filled circle at each vertex.

        for p in self._disp(self.stop_line):  # Visit all selected stop-line endpoints.
            cv2.circle(img, tuple(int(v) for v in p), 5, LINE_COLOR, -1)  # Draw red endpoint markers.
        if len(self.stop_line) == 2:  # Draw the full stop line when both endpoints exist.
            a, b = self._disp(self.stop_line)  # Unpack the two endpoints in display coordinates.
            cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), LINE_COLOR, 3)  # Draw a red segment between them.

        for p in self._disp(self.direction):  # Visit each lane-direction point.
            cv2.circle(img, tuple(int(v) for v in p), 5, DIR_COLOR, -1)  # Draw a marker for each direction point.
        if len(self.direction) == 2:  # Draw the direction arrow only when both points are available.
            a, b = self._disp(self.direction)  # Unpack the upstream and downstream display points.
            cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b),  # Draw an arrow from the upstream to the downstream point.
                            DIR_COLOR, 2, tipLength=0.15)  # Set the arrow color, thickness and arrowhead size.

        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)  # Draw a black background for the instruction bar.
        cv2.putText(img, self.message, (8, 21), cv2.FONT_HERSHEY_SIMPLEX,  # Place the current instruction text on the display.
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)  # Set readable text scale, white color, thickness and antialiasing.
        return img  # Return the annotated image for display.

    # ---------- save ----------
    def to_config(self, video_path):  # Build and validate the configuration from the selected geometry.
        h, w = self.frame.shape[:2]  # Read the original image dimensions.
        (x1, y1), (x2, y2) = self.direction  # Unpack the two lane-direction coordinate pairs.
        length = math.hypot(x2 - x1, y2 - y1)  # Calculate the Euclidean length of the lane-direction vector.
        if length == 0:  # Detect identical direction points.
            raise ValueError("Lane direction needs two distinct points")  # Reject a zero-length lane direction.
        unit = [(x2-x1)/length, (y2-y1)/length]  # Normalize the direction vector to unit length.
        return validate_roi({  # Build the configuration and pass it through the shared validator.
            "video": os.path.basename(video_path),  # Save the source video filename without its directory.
            "frame_width": w,  # Save the original video width.
            "frame_height": h,  # Save the original video height.
            "roi_polygon": self.roi,  # Store the selected ROI polygon vertices.
            "stop_line": self.stop_line,  # Store the two stop-line endpoints.
            "lane_direction": {  # Group the lane-direction geometry in a nested dictionary.
                "points": self.direction,      # upstream -> downstream
                "unit_vector": unit,           # (dx, dy), points toward the stop line
            },  # Close the nested lane-direction dictionary.
        })  # Return the validated configuration dictionary.

    def save(self, path, video_path):  # Save the selected geometry to the specified file.
        config = self.to_config(video_path)  # Build and validate the configuration before writing.
        with open(path, "w", encoding="utf-8") as f:  # Open the JSON file for writing with UTF-8 encoding.
            json.dump(config, f, indent=2)  # Serialize the configuration using readable indentation.
        print(f"Saved {path}")  # Confirm the saved output path.


def read_frame(video_path, frame_idx):  # Read a selected frame from a video file.
    if frame_idx < 0:  # Reject a negative frame index.
        raise ValueError("Frame index must be non-negative")  # Report the invalid frame number.
    cap = cv2.VideoCapture(video_path)  # Open the input video with OpenCV.
    if not cap.isOpened():  # Check whether the video was opened successfully.
        sys.exit(f"Cannot open video: {video_path}")  # Exit if the video cannot be opened.
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)  # Seek to the requested zero-based frame index.
    ok, frame = cap.read()  # Read the selected frame and its success flag.
    cap.release()  # Release the video capture when finished.
    if not ok:  # Check whether frame decoding succeeded.
        sys.exit(f"Cannot read frame {frame_idx} from {video_path}")  # Exit with an explanatory message if decoding failed.
    return frame  # Return the original video frame.


def main():  # Define the interactive tool's command-line entry point.
    ap = argparse.ArgumentParser(description="Select ROI, stop line and lane direction")  # Create the argument parser.
    ap.add_argument("--video", required=True)  # Require an input video path.
    ap.add_argument("--frame", type=int, default=150, help="frame index to draw on")  # Accept the frame index to be used for drawing.
    ap.add_argument("--out", default="configs/roi_config.json")  # Set the default ROI configuration output path.
    ap.add_argument("--max_width", type=int, default=1600,  # Accept the maximum automatic display width.
                    help="the window is shrunk to this width if the frame is wider")  # Explain when the display will be reduced in size.
    ap.add_argument("--zoom", type=float, default=None,  # Accept an optional explicit zoom scale.
                    help="force a display zoom (e.g. 2 for small videos)")  # Describe the zoom option with an example.
    args = ap.parse_args()  # Read the supplied command-line options.

    if args.max_width <= 0 or (args.zoom is not None and (not math.isfinite(args.zoom) or args.zoom <= 0)):  # Validate the display width and optional zoom before opening the GUI.
        ap.error("Display width/zoom must be positive")  # Report invalid width or zoom through argparse.
    frame = read_frame(args.video, args.frame)  # Read the selected original video frame.
    if args.zoom is not None:  # Check whether a custom zoom scale was supplied.
        scale = args.zoom  # Use the explicitly requested display scale.
    else:  # Otherwise calculate a default display scale.
        # small videos (like 912 px wide) are enlarged so clicks are more precise
        scale = min(args.max_width / frame.shape[1], 1.75)  # Limit automatic enlargement to 1.75 times the original size.

    tool = ROITool(frame, scale)  # Create the interactive geometry editor.
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)  # Open an automatically sized OpenCV window.
    cv2.setMouseCallback(WINDOW, tool.on_mouse)  # Register the editor's mouse-event callback.

    while True:  # Keep updating the window until the user exits or saves.
        cv2.imshow(WINDOW, tool.render())  # Render and display the current editor state.
        key = cv2.waitKey(30) & 0xFF  # Wait briefly for keyboard input and extract the key code.
        if key in (ord("q"), 27):  # Recognize either the q key or Escape as quit.
            break  # Exit the editor loop without saving.
        elif key == ord("n"):  # Recognize the n key for finishing the ROI polygon.
            tool.finish_roi()  # Finalize the polygon if enough points exist.
        elif key == ord("u"):  # Recognize the u key for undo.
            tool.undo()  # Undo the most recent geometry action.
        elif key == ord("r"):  # Recognize the r key for reset.
            tool.reset()  # Clear the selected geometry.
        elif key == ord("s"):  # Recognize the s key for saving.
            if tool.is_complete():  # Check that all required points have been selected.
                os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)  # Create the output directory if necessary.
                try:  # Attempt to validate and save the configuration.
                    tool.save(args.out, args.video)  # Write the geometry to the requested JSON file.
                except ValueError as e:  # Catch geometry-validation errors.
                    tool.message = str(e)  # Show the error in the editor's instruction bar.
                    continue  # Keep the editor open so the user can correct the geometry.
                break  # Exit the loop after a successful save.
            tool.message = "Not finished: ROI (n), 2 stop line points, 2 direction points"  # Explain which selections must be finished before saving.

    cv2.destroyAllWindows()  # Close the OpenCV windows.


if __name__ == "__main__":  # Start the GUI only when this script is executed directly.
    main()  # Run the interactive ROI selection tool.
