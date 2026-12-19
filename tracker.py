"""YOLO + ByteTrack vehicle tracking -> CSV (Ultralytics tracking API)."""
import argparse
import csv
import os

import cv2

from detector import VEHICLE_CLASSES, load_model

COLUMNS = ["clip_id", "frame_idx", "track_id", "x1", "y1", "x2", "y2",
           "center_x", "center_y", "confidence", "class_name"]


def track_video(video, out_csv, clip_id=None, weights="yolo11n.pt",
                conf=0.25, imgsz=960, device=None):
    clip_id = clip_id or os.path.splitext(os.path.basename(video))[0]
    model = load_model(weights)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")

    rows, frame_idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # persist=True keeps ByteTrack state between calls (consistent IDs).
        # Frames are fed one by one, so frame_idx is the true 0-based index
        # and empty frames simply produce no rows.
        r = model.track(frame, persist=True, tracker="bytetrack.yaml",
                        classes=list(VEHICLE_CLASSES), conf=conf,
                        imgsz=imgsz, device=device, verbose=False)[0]
        if r.boxes is not None and r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, c, k in zip(
                    r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                    r.boxes.conf.tolist(), r.boxes.cls.int().tolist()):
                rows.append([clip_id, frame_idx, tid,
                             round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2),
                             round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2),
                             round(c, 4), VEHICLE_CLASSES[k]])
        frame_idx += 1
    cap.release()

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"{frame_idx} frames, {len(rows)} track rows -> {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--out", default="tracks.csv")
    p.add_argument("--clip_id", default=None)
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    track_video(a.video, a.out, a.clip_id, a.weights, a.conf, a.imgsz, a.device)
