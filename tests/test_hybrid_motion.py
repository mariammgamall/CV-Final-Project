import unittest

import pandas as pd

from hybrid_motion import classify


def make_tracks(positions, frames=None):
    if frames is None:
        frames = range(len(positions))

    return pd.DataFrame({
        "clip_id": "synthetic",
        "frame_idx": list(frames),
        "track_id": 1,
        "x": positions,
        "y": 100.0,
        "w": 20.0,
        "h": 10.0
    })


class HybridMotionTests(unittest.TestCase):

    def test_stationary_vehicle(self):
        result = classify(make_tracks([100] * 20))
        self.assertEqual(result.iloc[-1].state, "stopped")

    def test_moving_vehicle(self):
        result = classify(make_tracks(
            [100 + 3*i for i in range(20)]
        ))
        self.assertEqual(result.iloc[-1].state, "moving")

    def test_resume_detection(self):
        positions = [100] * 20 + [
            100 + 3*i for i in range(1, 11)
        ]

        result = classify(make_tracks(positions))

        self.assertEqual(result.iloc[19].state, "stopped")

        resumed = result[
            (result.frame_idx >= 20)
            & (result.state == "moving")
        ]

        self.assertFalse(resumed.empty)
        self.assertLessEqual(resumed.frame_idx.min(), 23)

    def test_small_jitter(self):
        positions = [100, 100.2, 99.8, 100] * 5

        result = classify(make_tracks(positions))

        self.assertEqual(result.iloc[-1].state, "stopped")

    def test_gap_reset(self):
        frames = list(range(15)) + [30, 31]

        result = classify(
            make_tracks([100] * 17, frames)
        )

        self.assertEqual(result.iloc[14].state, "stopped")
        self.assertEqual(result.iloc[15].state, "unknown")

    def test_prediction_coverage(self):
        tracks = make_tracks([100] * 20)

        result = classify(tracks)

        self.assertEqual(len(result), len(tracks))
        self.assertFalse(result.duplicated(
            ["clip_id", "frame_idx", "track_id"]
        ).any())

    def test_duplicate_rejection(self):
        tracks = make_tracks([100] * 10)
        tracks = pd.concat([tracks, tracks.iloc[[0]]])

        with self.assertRaises(ValueError):
            classify(tracks)


if __name__ == "__main__":
    unittest.main()
