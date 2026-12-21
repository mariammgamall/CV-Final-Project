"""Regression tests for raw-video geometry without real tracker dependencies."""

import sys  # Enable imports from the module source directory.
import unittest  # Use the standard Python unit testing framework.
from pathlib import Path  # Resolve the project root independently of the working directory.

import numpy as np  # Construct a test image and verify direction vectors.
import pandas as pd  # Build small deterministic tracking tables.

ROOT = Path(__file__).resolve().parents[1]  # Locate the repository root.
sys.path.insert(0, str(ROOT / "src"))  # Make the shared project modules importable.

from common import (  # Import existing validators and queue-count functions.
    TRACK_COLUMNS,  # Use the canonical tracking CSV schema.
    load_roi,  # Load and validate the raw configuration.
    in_roi,  # Check membership of a point inside the counting polygon.
    validate_tracks,  # Normalize and validate the test tracking table.
    validate_track_geometry,  # Reject observations outside the raw clip geometry.
    queue_counts,  # Compute stopped and unknown counts for every frame.
)
from two_frame_baseline import run  # Apply the existing two-frame classifier.
from visualizer import render_geometry  # Draw the ROI on a raw-sized frame.

RAW_ROI = load_roi(ROOT / "configs" / "roi_config_raw.json")  # Read the actual raw ROI.


class RawROITests(unittest.TestCase):  # Group the raw-specific regression cases.
    def test_raw_config_dimensions_and_direction(self):  # Check raw metadata and unit direction.
        self.assertEqual(RAW_ROI["video"], "cam4_dev_001_raw.mp4")  # Confirm the intended footage.
        self.assertEqual((RAW_ROI["frame_width"], RAW_ROI["frame_height"]), (640, 480))  # Check the original raw dimensions.
        points = np.asarray(RAW_ROI["lane_direction"]["points"], dtype=float)  # Read lane-direction endpoints.
        delta = points[1] - points[0]  # Calculate upstream-to-downstream displacement.
        expected = delta / np.linalg.norm(delta)  # Calculate the normalized lane direction.
        np.testing.assert_allclose(RAW_ROI["lane_direction"]["unit_vector"], expected, atol=5e-4)  # Verify that the stored direction matches the endpoints.

    def test_raw_roi_membership(self):  # Check the center-based ROI membership policy.
        polygon = RAW_ROI["roi_polygon"]  # Retrieve the actual raw counting polygon.
        self.assertTrue(in_roi(286, 263, polygon))  # Include the known interior point.
        self.assertFalse(in_roi(286, 200, polygon))  # Exclude a point outside the lane.
        self.assertTrue(in_roi(*polygon[0], polygon))  # Include an exact polygon boundary vertex.

    def test_raw_render_dimensions(self):  # Check that rendering preserves raw resolution.
        frame = np.zeros((480, 640, 3), dtype=np.uint8)  # Create a blank raw-sized BGR frame.
        annotated = render_geometry(frame, RAW_ROI)  # Render the stored lane geometry.
        self.assertEqual(annotated.shape, frame.shape)  # Ensure no resize or shape change occurs.

    def test_raw_rejects_invalid_track_coordinates(self):  # Check protection against mismatched pixel coordinates.
        tracks = pd.DataFrame([("raw_fixture", 0, 1, 800, 260, 30, 16)], columns=TRACK_COLUMNS)  # Use an x center valid in the old width but outside the raw width.
        tracks = validate_tracks(tracks)  # Normalize the tracking table.
        with self.assertRaises(ValueError):  # Expect the raw geometry validator to reject the center.
            validate_track_geometry(tracks, RAW_ROI, 430)  # Validate against the full raw clip.

    def test_raw_queue_count_and_unknowns(self):  # Verify counting over a raw-geometry toy fixture.
        rows = [  # Construct two vehicles inside the raw polygon for consecutive frames.
            ("raw_fixture", 0, 1, 300, 263, 30, 16),  # Stationary vehicle, first observation.
            ("raw_fixture", 1, 1, 300, 263, 30, 16),  # Same vehicle at the same center.
            ("raw_fixture", 0, 2, 350, 255, 30, 16),  # Moving vehicle, first observation.
            ("raw_fixture", 1, 2, 348, 255, 30, 16),  # Move two pixels downstream.
        ]  # End the deterministic test observations.
        tracks = validate_tracks(pd.DataFrame(rows, columns=TRACK_COLUMNS))  # Validate and sort the canonical tracking table.
        validate_track_geometry(tracks, RAW_ROI, 3)  # Confirm all centers and indices fit the short test clip.
        states = run(tracks, 1.0)  # Classify motion using the existing one-pixel test threshold.
        counts = queue_counts(tracks, states, RAW_ROI["roi_polygon"], 3, "raw_fixture")  # Count states across all three test frames.
        self.assertEqual(counts.queue_count.tolist(), [0, 1, 0])  # Only the stationary vehicle is queued at frame one.
        self.assertEqual(counts.unknown_count.tolist(), [2, 0, 0])  # Both first observations are unknown; the empty frame has zero counts.


if __name__ == "__main__":  # Allow the raw test module to be run directly.
    unittest.main(verbosity=2)  # Execute all raw-specific regression tests.
