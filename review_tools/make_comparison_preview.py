"""Combine the three method previews. Ground truth is shown only on labeled frames."""
import argparse
import cv2
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--two-frame", required=True)
    parser.add_argument("--state-machine", required=True)
    parser.add_argument("--motion-trend", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--clip-id", default="cam4_dev_001_raw")
    args = parser.parse_args()
    caps = [cv2.VideoCapture(path) for path in (args.two_frame, args.state_machine, args.motion_trend)]
    if not all(c.isOpened() for c in caps):
        raise ValueError("Could not open every preview")
    meta = [(int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
             int(c.get(cv2.CAP_PROP_FRAME_COUNT)), round(c.get(cv2.CAP_PROP_FPS), 3)) for c in caps]
    if len(set(meta)) != 1 or meta[0][3] <= 0:
        raise ValueError("Preview metadata differ")
    w, h, total, fps = meta[0]
    gt = pd.read_csv(args.truth)
    gt = gt[gt.clip_id == args.clip_id]
    manual_counts = dict(zip(gt.frame_idx, gt.stopped_count))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w*2, h*2))
    if not writer.isOpened():
        raise ValueError("Could not open output writer")
    try:
        for f in range(total):
            decoded = [c.read() for c in caps]
            if not all(ok for ok, _ in decoded):
                raise ValueError(f"Failed to decode all previews at frame {f}")
            panel = np.full((h,w,3),(28,32,37),dtype=np.uint8)
            def line(text, x, y, size=.72, color=(240,240,240)):
                cv2.putText(panel,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
            line("DEVELOPMENT COMPARISON",24,39,.9)
            line(f"Frame {f} / {total-1}  |  {f/fps:.1f} s",24,78)
            line("Manual stopped count",24,130)
            label = str(manual_counts[f]) if f in manual_counts else "Not annotated"
            line(label,24,183,1.25,(100,225,255))
            line("Manual labels: every 10 frames",24,221,.62)
            line("Two-Frame: 0.75 px/frame (selected on dev)",24,267,.58)
            line("Other methods: supplied parameters",24,298,.62)
            line("Red: stopped   Green: moving",24,344,.62)
            line("Orange: unknown   Gray: outside ROI",24,375,.62)
            line("Preliminary results - not held-out test",24,438,.64,(100,225,255))
            frames = [im for _, im in decoded]
            writer.write(np.vstack([np.hstack(frames[:2]),np.hstack([frames[2],panel])]))
    finally:
        for c in caps: c.release()
        writer.release()

if __name__ == "__main__":
    main()
