# Vehicle detector weights

The detector uses the third-party **YOLO11m fine-tuned on VisDrone-DET** checkpoint published by **dronefreak** on Hugging Face. The team uses it for inference. It was not trained by the team. The [model card](https://huggingface.co/dronefreak/visdrone-yolov11m/blob/f461b87a3111f1ded7915b8326be68a503532891/README.md) lists Voxel51/VisDrone2019-DET and AGPL-3.0. Its benchmark results do not measure NGSIM performance.

- Repository: [dronefreak/visdrone-yolov11m](https://huggingface.co/dronefreak/visdrone-yolov11m)
- Revision: `f461b87a3111f1ded7915b8326be68a503532891`
- Artifact: [best.pt](https://huggingface.co/dronefreak/visdrone-yolov11m/resolve/f461b87a3111f1ded7915b8326be68a503532891/best.pt), 40,595,948 bytes.
- SHA-256: `d29ca86813dbaf7bd1d9d0c1387ce39cc50840635de2696bc4f25dc77ca3769d`

## PowerShell

Run from the repository root with Python 3.12 and the project dependencies. The CPU verification used torch 2.8.0+cpu, torchvision 0.23.0+cpu, ultralytics 8.4.249 and lap 0.5.14. Keep the checkpoint outside Git. Verify the digest before loading.

```powershell
$weights = Join-Path $env:TEMP "marisia-visdrone-best.pt"
if (!(Test-Path $weights)) {
    curl.exe -fL "https://huggingface.co/dronefreak/visdrone-yolov11m/resolve/f461b87a3111f1ded7915b8326be68a503532891/best.pt" -o $weights
}
if ((Get-FileHash $weights -Algorithm SHA256).Hash -ne "d29ca86813dbaf7bd1d9d0c1387ce39cc50840635de2696bc4f25dc77ca3769d") { throw "Unexpected checkpoint" }
python -m unittest discover -s tests
python tracker.py data/cam4_dev_001_raw.mp4 --weights $weights --device cpu --out runs/seams/tracks.csv
python tracker.py data/cam4_test_001_raw.mp4 --weights $weights --device cpu --out runs/seams/test_tracks.csv
```

Use the original raw videos from dataset_info.md. Choose a fresh output folder for each run. The shared detector uses six 320-pixel crops resized to 640, nominal overlap 0.25, confidence 0.10, class-agnostic suppression, tile NMS IoU 0.50 and optional oversized-box containment 0.80. A crop-edge check runs before tile NMS. Both clips use the same settings. Tracker IDs are run-local. Regenerate predictions and rematch stop events after replacing exports.
