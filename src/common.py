"""Shared, validated data contract for Mariam, Marisia, Nancy and Karen."""
import json  # Read ROI configuration from JSON files.
import warnings  # Issue warnings when the frame count is inferred.
import cv2  # Use OpenCV for polygon geometry tests.
import numpy as np  # Use NumPy for numeric arrays and geometry.
import pandas as pd  # Use pandas for CSV tables and joins.

KEYS = ["clip_id", "frame_idx", "track_id"]  # Identify each observation uniquely across clips.
TRACK_COLUMNS = KEYS + ["x", "y", "w", "h"]  # Define the required tracking columns, including box center and size.
PRED_COLUMNS = KEYS + ["method", "state"]  # Define the agreed output schema for predictions.
STATES = {"stopped", "moving", "unknown"}  # List the only permitted motion-state labels.
METHOD = "two_frame"  # Identify the two-frame classification method.


def validate_roi(cfg):  # Validate the ROI geometry before using it.
    """Check geometry. Camera/lane correctness still requires a visual review."""
    w, h = cfg["frame_width"], cfg["frame_height"]  # Read the original video width and height.
    if not isinstance(w, int) or not isinstance(h, int) or min(w, h) <= 0:  # Reject non-integer or non-positive frame dimensions.
        raise ValueError("Invalid frame dimensions")  # Stop with an explanatory error for invalid dimensions.
    def points(value, min_len, exact=False):  # Validate one array of geometry points.
        a = np.asarray(value, dtype=float)  # Convert coordinates to a numeric array.
        if a.ndim != 2 or a.shape[1] != 2 or len(a) < min_len or (exact and len(a) != min_len):  # Check coordinate pairs and the required number of points.
            raise ValueError("Invalid point array")  # Reject incorrectly shaped or incomplete points.
        if not np.isfinite(a).all() or (a < 0).any() or (a[:, 0] >= w).any() or (a[:, 1] >= h).any():  # Check that every coordinate is finite and within the frame.
            raise ValueError("Points must lie inside original frame")  # Reject points outside the video coordinate system.
        if not np.equal(a, np.round(a)).all():  # Require whole-pixel coordinates.
            raise ValueError("ROI/line points must be integer original-pixel coordinates")  # Explain the original-pixel coordinate requirement.
        if len(np.unique(a, axis=0)) != len(a):  # Check whether any point is repeated.
            raise ValueError("Duplicate geometry points")  # Reject duplicate geometry points.
        return a  # Return the validated coordinate array.
    poly = points(cfg["roi_polygon"], 3)  # Require at least three vertices for the ROI polygon.
    # Reject self-intersecting or zero-area polygons, including touching non-adjacent edges.
    def orient(a, b, c):  # Calculate the orientation of three points.
        u, v = b-a, c-a  # Form vectors from the first point to the other two.
        return u[0]*v[1]-u[1]*v[0]  # Return the signed two-dimensional cross product.
    def intersects(a,b,c,d):  # Check whether two line segments intersect.
        if np.any(np.maximum(a,b) < np.minimum(c,d)) or np.any(np.maximum(c,d) < np.minimum(a,b)):  # First rule out segments with non-overlapping bounding ranges.
            return False  # Return false because separated segments cannot intersect.
        return orient(a,b,c)*orient(a,b,d) <= 0 and orient(c,d,a)*orient(c,d,b) <= 0  # Use orientation signs to detect crossing or touching segments.
    n=len(poly)  # Count the ROI polygon vertices.
    for i in range(n):  # Iterate over the first polygon edge.
        for j in range(i+1,n):  # Compare it with each later edge once.
            if j == i+1 or (i == 0 and j == n-1):  # Skip adjacent edges, including the first and last edges.
                continue  # Move to the next edge pair.
            if intersects(poly[i],poly[(i+1)%n],poly[j],poly[(j+1)%n]):  # Check the selected pair of non-adjacent polygon edges.
                raise ValueError("ROI polygon self-intersects")  # Reject self-intersecting polygons.
    if abs(cv2.contourArea(poly.astype(np.float32))) < 1:  # Check the absolute area of the polygon in square pixels.
        raise ValueError("ROI has no usable area")  # Reject degenerate polygons with negligible area.
    line = points(cfg["stop_line"], 2, True)  # Require exactly two stop-line endpoints.
    direction = points(cfg["lane_direction"]["points"], 2, True)  # Require exactly two lane-direction points.
    delta = direction[1]-direction[0]  # Calculate the vector from upstream to downstream.
    unit = delta/np.linalg.norm(delta)  # Normalize the direction vector to unit length.
    supplied = np.asarray(cfg["lane_direction"]["unit_vector"], dtype=float)  # Read the unit vector stored in the configuration.
    if supplied.shape != (2,) or not np.isfinite(supplied).all() or not np.allclose(supplied,unit,atol=5e-4):  # Check shape, finiteness and agreement with the computed vector.
        raise ValueError("Lane unit vector inconsistent with direction points")  # Reject inconsistent lane-direction data.
    # Check the whole ROI lies before/on the stop line and arrow points toward it.
    v = line[1]-line[0]  # Form the vector along the stop line.
    normal = np.array([-v[1],v[0]]) / np.linalg.norm(v)  # Calculate a normalized vector perpendicular to the stop line.
    a,b = (direction-line[0]) @ normal  # Project both direction points onto the stop-line normal.
    if abs(a) <= abs(b) or a*b < 0:  # Require the arrow to approach the line without crossing it.
        raise ValueError("Lane arrow must run upstream to downstream, toward the stop line")  # Reject incorrectly oriented lane arrows.
    side = np.sign(a)  # Find which side of the stop line is upstream.
    if np.any(((poly-line[0]) @ normal)*side < -1e-6):  # Check that every polygon vertex is on the upstream side.
        raise ValueError("ROI crosses downstream of stop line")  # Reject an ROI that crosses the stop line.
    return cfg  # Return the validated configuration unchanged.


def load_roi(path):  # Load the ROI configuration from a file.
    with open(path, encoding="utf-8") as f:  # Open the JSON file using UTF-8 encoding.
        return validate_roi(json.load(f))  # Parse and validate the configuration before returning it.


def in_roi(x, y, polygon):  # Test whether one point is inside the ROI.
    return cv2.pointPolygonTest(np.asarray(polygon,dtype=np.float32), (float(x),float(y)), False)>=0  # Use OpenCV's polygon test; count boundary points as inside.


def _keys(df, clip_id=None):  # Normalize and validate the shared table keys.
    df=df.copy()  # Copy the table to avoid changing the caller's data.
    if "frame" in df.columns:  # Recognize the legacy frame-column name.
        if "frame_idx" in df.columns:  # Detect both frame-column names in the same table.
            raise ValueError("Ambiguous frame/frame_idx columns")  # Reject ambiguous frame numbering.
        df=df.rename(columns={"frame":"frame_idx"})  # Rename the legacy column to the agreed name.
    if "clip_id" not in df:  # Check whether the clip identifier is missing.
        if not clip_id:  # Require an explicit clip identifier for legacy data.
            raise ValueError("Legacy CSV requires explicit --clip-id")  # Explain how to supply the missing clip identifier.
        df.insert(0,"clip_id",clip_id)  # Insert the supplied clip ID as the first column.
    if not set(KEYS).issubset(df.columns):  # Check that all required identifying columns are present.
        raise ValueError(f"Required key columns: {KEYS}")  # Report the required key columns.
    if df.clip_id.isna().any() or not df.clip_id.map(lambda s: isinstance(s,str) and bool(s.strip())).all():  # Require a nonempty string clip ID in every row.
        raise ValueError("clip_id must be a non-empty string")  # Reject missing or invalid clip identifiers.
    if clip_id is not None:  # Apply the requested clip filter when one is supplied.
        if len(df) and clip_id not in set(df.clip_id):  # Check that the selected clip exists in a nonempty table.
            raise ValueError(f"clip_id {clip_id!r} not found")  # Reject a clip ID that is absent from the data.
        df=df.loc[df.clip_id==clip_id].copy()  # Keep only observations belonging to the selected clip.
    for c in ["frame_idx","track_id"]:  # Validate frame indices and track IDs in turn.
        a=pd.to_numeric(df[c],errors="raise")  # Convert each key column to numeric values.
        if not np.isfinite(a).all() or (a<0).any() or (a%1!=0).any():  # Require finite, nonnegative whole numbers.
            raise ValueError(f"{c} must be a non-negative integer")  # Reject invalid frame indices or track IDs.
        df[c]=a.astype("int64")  # Store identifiers using 64-bit integers.
    if df.duplicated(KEYS).any():  # Check for repeated clip, frame and track combinations.
        raise ValueError(f"Duplicate records for {KEYS}")  # Reject duplicate observations rather than double-counting them.
    return df.sort_values(KEYS).reset_index(drop=True)  # Sort by the shared keys and reset the row index.


def validate_tracks(df, clip_id=None):  # Validate all tracking-table fields.
    df=_keys(df,clip_id)  # Normalize and validate the identifying columns.
    if not set(TRACK_COLUMNS).issubset(df.columns):  # Check for missing required tracking columns.
        raise ValueError(f"Expected track columns: {TRACK_COLUMNS}")  # Report the complete required tracking schema.
    for c in ["x","y","w","h"]:  # Validate each bounding-box coordinate or dimension.
        df[c]=pd.to_numeric(df[c],errors="raise")  # Convert the column to numeric values.
        if not np.isfinite(df[c]).all():  # Check for missing or infinite coordinate values.
            raise ValueError(f"Non-finite {c}")  # Reject non-finite box data.
    if (df[["w","h"]]<=0).any().any():  # Require strictly positive box width and height.
        raise ValueError("Box dimensions must be positive")  # Reject zero-sized or negative-sized boxes.
    return df  # Return the validated tracking table.


def load_tracks(path, clip_id=None):  # Read a tracking CSV and validate its contents.
    return validate_tracks(pd.read_csv(path,dtype={"clip_id":str}),clip_id)  # Preserve clip IDs as strings while loading and filtering.


def validate_states(df, clip_id=None, method=None, allow_truth=False):  # Validate predicted states or explicitly permitted truth labels.
    df=df.copy()  # Copy the table before filtering or modifying it.
    if "method" in df:  # Check whether a method column is present.
        if method is not None:  # Use the requested method when supplied.
            df=df.loc[df.method==method].copy()  # Keep only predictions from that method.
        elif df.method.nunique()>1:  # Detect an ambiguous table containing multiple methods.
            raise ValueError("Select one method explicitly")  # Require the caller to select one method.
        if df.method.isna().any() or not df.method.map(lambda s:isinstance(s,str) and bool(s.strip())).all():  # Require nonempty string method labels.
            raise ValueError("Invalid method")  # Reject invalid method values.
    elif not allow_truth:  # Handle a missing method column for prediction data.
        if method is None:  # Check whether a legacy method was explicitly provided.
            raise ValueError("Predictions require method (or pass explicit --method for legacy CSV)")  # Reject predictions without a method identifier.
        df["method"]=method  # Fill the missing method column with the supplied identifier.
    df=_keys(df,clip_id)  # Validate, filter and sort the observation keys.
    if "state" not in df or not df.state.isin(STATES).all():  # Require the state column and accepted state labels.
        raise ValueError("state must be stopped, moving or unknown")  # Reject unsupported or missing states.
    return df  # Return the validated state table.


def load_states(path, clip_id=None, method=None):  # Load a state CSV and select its requested method and clip.
    return validate_states(pd.read_csv(path,dtype={"clip_id":str}),clip_id,method)  # Read string clip IDs and validate the state table.


def join_states(tracks, states):  # Join tracking observations to their matching vehicle states.
    """Every observed vehicle must have exactly one prediction per selected method."""
    merged=tracks.merge(states[KEYS+["state"]],on=KEYS,how="outer",validate="one_to_one",indicator=True)  # Outer-join the shared keys and require exactly one match per key.
    if not (merged["_merge"]=="both").all():  # Check whether every observation exists in both tables.
        raise ValueError("Track/prediction keys differ; cannot silently treat missing states as moving")  # Reject missing or extra predictions instead of guessing a state.
    return merged.drop(columns="_merge")  # Remove the temporary merge-status column.


def single_clip(tracks, clip_id=None):  # Resolve the one clip represented by a video or ROI.
    ids=tracks.clip_id.unique()  # List the distinct clip IDs present in the tracks.
    if len(ids)>1:  # Check for tracks from more than one clip.
        raise ValueError("Select a single --clip-id per video/ROI")  # Require one clip for video processing.
    if len(ids)==1:  # Handle a table containing exactly one clip.
        if clip_id is not None and ids[0]!=clip_id:  # Check the requested identifier against the actual clip.
            raise ValueError("Selected clip does not match tracks")  # Report a mismatch between selected clip and tracks.
        return ids[0]  # Return the unique clip ID from the data.
    if not clip_id:  # Require a clip ID when the tracks table is empty.
        raise ValueError("Empty tracks require --clip-id")  # Explain the missing identifier requirement.
    return clip_id  # Return the explicitly supplied empty-clip identifier.


def validate_track_geometry(tracks, roi, frame_count=None):  # Check observations against the original video geometry.
    if ((tracks.x<0)|(tracks.x>=roi["frame_width"])|(tracks.y<0)|(tracks.y>=roi["frame_height"])).any():  # Detect box centers outside the configured frame dimensions.
        raise ValueError("Box centers outside original frame; confirm coordinate convention/resolution")  # Reject coordinates in the wrong frame system.
    if frame_count is not None:  # Validate frame indices when the total frame count is supplied.
        if not isinstance(frame_count,int) or frame_count<=0:  # Require a positive integer number of processed frames.
            raise ValueError("frame_count must be positive")  # Reject an invalid frame count.
        if (tracks.frame_idx>=frame_count).any():  # Detect observations beyond the end of the clip.
            raise ValueError("Track frame outside clip")  # Reject out-of-range frame indices.


def queue_counts(tracks, states, polygon, frame_count=None, clip_id=None):  # Calculate stopped and unknown counts for every frame.
    """One row per frame, including empty frames; unknown is reported but not queued."""
    clip=single_clip(tracks,clip_id)  # Resolve the single clip to be counted.
    df=join_states(tracks,states)  # Match each observed vehicle with its predicted state.
    if frame_count is None:  # Infer the frame count only if it was not supplied.
        if tracks.empty:  # Check whether there are any observations to infer from.
            raise ValueError("Empty tracks require explicit frame_count")  # Require an explicit frame count for an empty clip.
        warnings.warn("Frame count inferred from last detection; specify full processed clip length for evaluation")  # Warn that inferred length may omit trailing empty frames.
        frame_count=int(tracks.frame_idx.max())+1  # Infer the minimum length from the highest observed frame index.
    if not isinstance(frame_count,int) or frame_count<=0 or (tracks.frame_idx>=frame_count).any():  # Validate length and ensure all observations fit within it.
        raise ValueError("Invalid frame_count or out-of-range observations")  # Reject an invalid frame range.
    inside=np.asarray([in_roi(x,y,polygon) for x,y in zip(df.x,df.y)],dtype=bool)  # Build a Boolean mask for box centers inside or on the ROI.
    df["queue_count"]=inside & (df.state=="stopped")  # Mark only stopped vehicles inside the ROI as queued.
    df["unknown_count"]=inside & (df.state=="unknown")  # Count unknown-state vehicles separately inside the ROI.
    counts=df.groupby("frame_idx")[["queue_count","unknown_count"]].sum().reindex(range(frame_count),fill_value=0).astype(int)  # Sum masks by frame and fill missing frames with zero counts.
    counts=counts.rename_axis("frame_idx").reset_index()  # Turn the frame index into a regular named column.
    counts.insert(0,"clip_id",clip)  # Include the clip ID as the first output column.
    return counts  # Return the per-frame count table.
