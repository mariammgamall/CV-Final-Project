"""Vehicle detection with a pretrained Ultralytics YOLO checkpoint.

Works with COCO weights and aerial checkpoints (e.g. VisDrone/UAVDT). Classes are
mapped BY NAME (not id) to the team's 4 output names. Optional overlapping-tile
inference (SAHI-style) helps with very small vehicles in aerial views.
"""
import numpy as np
from ultralytics import YOLO

# Team output classes (index = class id passed to the tracker)
OUT_CLASSES = ["car", "motorcycle", "bus", "truck"]

# checkpoint class name -> output class name. Anything else is ignored.
#   COCO:     car, motorcycle, bus, truck
#   VisDrone: car, van->car, truck, bus, motor->motorcycle
#             (pedestrian, people, bicycle, tricycle, awning-tricycle, others ignored)
#   UAVDT:    car, truck, bus
NAME_MAP = {"car": "car", "van": "car", "motorcycle": "motorcycle", "motor": "motorcycle",
            "bus": "bus", "truck": "truck"}


def resolve_device(device=None):
    """'auto'/None -> first CUDA GPU if available, else CPU. Else pass through."""
    if device in (None, "", "auto"):
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    return device


def load_model(weights="yolo11n.pt"):
    """Load a pretrained YOLO checkpoint (local path or auto-downloaded name)."""
    return YOLO(weights)


def class_ids(model):
    """{checkpoint class id: output class id} for the vehicle classes it has."""
    return {i: OUT_CLASSES.index(NAME_MAP[n.lower()])
            for i, n in model.names.items() if n.lower() in NAME_MAP}


def _tile_origins(W, H, tile, overlap):
    tw, th = min(tile, W), min(tile, H)
    sx, sy = max(1, int(tw * (1 - overlap))), max(1, int(th * (1 - overlap)))
    xs = list(range(0, W - tw + 1, sx)); ys = list(range(0, H - th + 1, sy))
    if xs[-1] + tw < W: xs.append(W - tw)
    if ys[-1] + th < H: ys.append(H - th)
    return [(x, y, tw, th) for y in ys for x in xs]


def detect_frame(model, frame, conf=0.25, imgsz=960, device=None, tile=0,
                 overlap=0.25, iou=0.5):
    """Detect vehicles in one BGR frame.

    tile=0: one full-frame pass. tile>0: overlapping tile x tile crops, each
    run at `imgsz`, boxes shifted back and merged with per-class NMS.
    Returns an (N, 6) float array [x1, y1, x2, y2, conf, out_class_id] in
    ORIGINAL frame pixel coordinates (N may be 0).
    """
    ids = class_ids(model)
    if not ids:
        raise ValueError(f"No vehicle classes in checkpoint classes: {model.names}")
    dev = resolve_device(device)
    H, W = frame.shape[:2]
    if tile and tile < max(W, H):
        origins = _tile_origins(W, H, tile, overlap)
        crops = [frame[y:y + h, x:x + w] for x, y, w, h in origins]
    else:
        origins, crops = [(0, 0, W, H)], [frame]
    res = model.predict(crops, classes=list(ids), conf=conf, imgsz=imgsz,
                        device=dev, verbose=False)
    out = []
    for (ox, oy, _, _), r in zip(origins, res):
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        xyxy = b.xyxy.cpu().numpy() + np.array([ox, oy, ox, oy], dtype=np.float32)
        cls = np.array([ids[int(k)] for k in b.cls.cpu().numpy()], dtype=np.float32)
        out.append(np.column_stack([xyxy, b.conf.cpu().numpy(), cls]))
    if not out:
        return np.zeros((0, 6), np.float32)
    det = np.concatenate(out).astype(np.float32)
    if len(origins) > 1:                      # merge duplicates from tile overlap
        import torch
        from torchvision.ops import batched_nms
        keep = batched_nms(torch.from_numpy(det[:, :4]), torch.from_numpy(det[:, 4]),
                           torch.from_numpy(det[:, 5]).long(), iou).numpy()
        det = det[keep]
    return det


if __name__ == "__main__":
    import sys
    import cv2
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f"Cannot read image: {sys.argv[1]}")
    for d in detect_frame(load_model(), img):
        print(d[:4].round(1), round(float(d[4]), 3), OUT_CLASSES[int(d[5])])
