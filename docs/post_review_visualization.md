# Post-review visualization

The annotated previews use the revised shared tracks, the original 640 × 480 raw Camera 4 footage, the saved raw ROI, and the fixed Two-Frame threshold (0.75 px/frame). They show the ID, ROI membership, motion state, and predicted queue count. Manual counts are displayed only at annotated frames in comparison panels. The revised development clip has 430 frames; the reviewed test clip has 600 frames; both previews use 10 FPS.

The supplied preview MP4 and PNG files were encoded using FFmpeg and Pillow from the verified CSV outputs; they are not recordings of a fresh detector or tracker run. The project's OpenCV visualizer remains the implementation for reproducing the same state and count overlays. The exact display style may differ.

For example, after combining the corrected shared inputs and predictions in the integration branch:

```powershell
python src/visualizer.py --video data/cam4_dev_001_raw.mp4 --tracks tracks.csv --states results/post_review/dev/predictions_two_frame.csv --roi configs/roi_config_raw.json --clip-id cam4_dev_001_raw --method two_frame --out results/queue_demo_dev.mp4 --title "Two-Frame 0.75"
python src/visualizer.py --video data/cam4_test_001_raw.mp4 --tracks test_tracks.csv --states results/post_review/test/predictions_two_frame.csv --roi configs/roi_config_raw.json --clip-id cam4_test_001_raw --method two_frame --out results/queue_demo_test.mp4 --title "Two-Frame 0.75"
```

For comparison, render each method with its corresponding prediction CSV, then pass the synchronized video files to `review_tools/make_comparison_preview.py` with the manual ground-truth CSV. The corrected results on the reviewed test footage are post-review results, not independent holdout validation.
