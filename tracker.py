"""YOLO + ByteTrack vehicle tracking -> CSV.

Detections come from detector.detect_frame (full-frame or tiled) and are fed to
Ultralytics' ByteTrack implementation (the same BYTETracker class that
model.track(..., tracker="bytetrack.yaml") uses internally).

Frames are processed sequentially (none skipped). frame_idx is the ORIGINAL
0-based video index, even with --start/--end. Every clip gets a fresh tracker,
so IDs are unique within a clip and never carry over between clips.
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace

from detector import OUT_CLASSES, class_ids, detect_frame, load_model, resolve_device

COLUMNS = [
    "clip_id", "frame_idx", "track_id",
    "x", "y", "w", "h"
]


def _draw(frame, rows):
    for r in rows:
        x1, y1, x2, y2 = (int(round(v)) for v in r[3:7])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (250, 197, 83), 1)
        cv2.putText(frame, f"ID {r[2]}", (x1, max(y1 - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (250, 197, 83), 1, cv2.LINE_AA)


def _tracker_cfg(path):
    if path == "candidate":
        # Same settings as the selected Colab run, bundled for the four-file handoff.
        return dict(tracker_type="bytetrack", track_high_thresh=0.25,
                    track_low_thresh=0.10, new_track_thresh=0.30,
                    track_buffer=30, match_thresh=0.8, fuse_score=True)
    p = path if os.path.isfile(path) else ROOT / "cfg" / "trackers" / path
    return dict(YAML.load(p))


def track_video(video, writer, model, clip_id, conf=0.25, imgsz=960, device="auto",
                start=0, end=None, tracker="bytetrack.yaml", tile=0, overlap=0.25,
                iou=0.5, preview=None, agnostic_nms=False, containment=None):
    """Track one clip, writing rows to the csv writer as they are produced.
    Returns a metadata dict."""
    if not os.path.isfile(video):
        raise FileNotFoundError(f"Video not found: {video}")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = total if end is None else min(end, total)          # end is exclusive
    if start < 0 or start >= total or end <= start:
        raise ValueError(f"Invalid frame range [{start}, {end}) for {total}-frame video")

    cfg = _tracker_cfg(tracker)
    trk = BYTETracker(IterableSimpleNamespace(**cfg))        # fresh state per clip
    dev = resolve_device(device)
    if not class_ids(model):
        raise ValueError("Checkpoint has no supported vehicle classes")

    pw = None
    if preview:
        os.makedirs(os.path.dirname(os.path.abspath(preview)), exist_ok=True)
        pw = cv2.VideoWriter(preview, cv2.VideoWriter_fourcc(*"mp4v"), fps or 10, (W, H))
        if not pw.isOpened():
            raise IOError(f"Cannot open preview writer: {preview}")

    for _ in range(start):                                   # sequential skip-ahead (exact)
        if not cap.grab():
            raise IOError(f"Could not reach start frame {start}")

    n_frames = n_rows = n_clamped = 0
    ids = set()
    idx = start
    while idx < end:
        ok, frame = cap.read()
        if not ok:
            print(f"[warn] {clip_id}: read failed at frame {idx}", file=sys.stderr)
            raise IOError(f"Incomplete video read at frame {idx}")
        det = detect_frame(model, frame, conf, imgsz, dev, tile, overlap, iou, agnostic_nms, containment)
        out = trk.update(Boxes(det, (H, W)))                 # (M, 8) or empty
        rows = []
        for x1, y1, x2, y2, tid, c, k, _ in (out if len(out) else []):
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
                n_clamped += 1
            if cx2 <= cx1 or cy2 <= cy1:                     # degenerate after clamping
                continue
            rows.append([clip_id, idx, int(tid),
                         round(float(cx1), 2), round(float(cy1), 2),
                         round(float(cx2), 2), round(float(cy2), 2),
                         round(float(cx1 + cx2) / 2, 2), round(float(cy1 + cy2) / 2, 2),
                         round(float(c), 4), OUT_CLASSES[int(k)]])
            ids.add(int(tid))
        # Export bounding boxes in the shared center-based format.
        csv_rows = []
        for row in rows:
            x1, y1, x2, y2 = row[3:7]
            csv_rows.append([
                row[0], row[1], row[2],
                row[7], row[8],
                round(x2 - x1, 2), round(y2 - y1, 2)
            ])

        writer.writerows(csv_rows)
        n_rows += len(rows)
        if pw is not None:
            _draw(frame, rows)
            pw.write(frame)
        n_frames += 1
        idx += 1
    cap.release()
    if pw is not None:
        pw.release()
    if n_rows == 0:
        raise RuntimeError(f"{clip_id}: no tracks produced")
    return dict(clip_id=clip_id, video=os.path.basename(video), conf=conf, imgsz=imgsz,
                tile=tile, tile_overlap=overlap if tile else None, nms_iou=iou if tile else None,
                agnostic_nms=agnostic_nms, containment=containment,
                device=dev, tracker=tracker, tracker_params=cfg, fps=fps, width=W, height=H,
                total_video_frames=total, first_frame=start, last_frame=idx - 1,
                processed_frames=n_frames, unique_tracks=len(ids), csv_rows=n_rows,
                boxes_clamped_to_frame=n_clamped)


def main():
    p = argparse.ArgumentParser(description="YOLO + ByteTrack -> tracks CSV")
    p.add_argument("videos", nargs="+", help="one or more videos (one clip each)")
    p.add_argument("--out", default="runs/tracks.csv")
    p.add_argument("--clip_id", default=None, help="single video only")
    p.add_argument("--weights", default="best.pt")
    p.add_argument("--conf", type=float, default=0.10)
    p.add_argument("--imgsz", type=int, default=640, help="inference size (per tile if --tile)")
    p.add_argument("--device", default="auto", help="auto | cpu | 0 (GPU)")
    p.add_argument("--start", type=int, default=0, help="first frame (0-based)")
    p.add_argument("--end", type=int, default=None, help="end frame (exclusive)")
    p.add_argument("--tile", type=int, default=320, help="tile size in px; 0 = no tiling")
    p.add_argument("--overlap", type=float, default=0.25, help="tile overlap fraction")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU for merging tiles")
    p.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=True, help="Ignore class in YOLO and tile NMS")
    p.add_argument("--containment", type=float, default=0.8, help="Experimental cross-class intersection / smaller area")
    p.add_argument("--tracker", default="candidate")
    p.add_argument("--preview", default=None, help="annotated mp4 (single video)")
    a = p.parse_args()
    if len(a.videos) > 1 and (a.clip_id or a.preview):
        p.error("--clip_id/--preview only apply to a single video")
    if not a.tile or a.containment == 0:
        a.containment = None
    if a.containment is not None and (not a.tile or not 0 < a.containment <= 1):
        p.error("--containment needs positive --tile and a threshold in (0, 1]")
    if a.tile < 0 or not 0 <= a.overlap < 1 or not 0 <= a.iou <= 1:
        p.error("Invalid tile size, overlap or IoU")
    clips = [a.clip_id or os.path.splitext(os.path.basename(v))[0] for v in a.videos]
    if len(set(clips)) != len(clips):
        p.error(f"duplicate clip_ids: {clips}")

    if a.weights == "best.pt" and not os.path.isfile(a.weights):
        p.error("Download VisDrone YOLO11m best.pt or pass --weights PATH")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    model = load_model(a.weights)
    metas = []
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for v, cid in zip(a.videos, clips):
            m = track_video(v, w, model, cid, a.conf, a.imgsz, a.device, a.start, a.end,
                            a.tracker, a.tile, a.overlap, a.iou, a.preview, a.agnostic_nms, a.containment)
            m["weights"] = a.weights
            f.flush()
            metas.append(m)
            print(f"{cid}: {m['processed_frames']} frames, {m['unique_tracks']} tracks, "
                  f"{m['csv_rows']} rows")
    meta_path = os.path.splitext(a.out)[0] + "_meta.json"
    with open(meta_path, "w") as f:
        json.dump(metas, f, indent=2)
    print(f"-> {a.out}, {meta_path}")


if __name__ == "__main__":
    main()
