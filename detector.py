"""Vehicle detection with a pretrained Ultralytics YOLO model (COCO classes)."""
from ultralytics import YOLO

# COCO class ids -> names
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def load_model(weights="yolo11n.pt"):
    """Load a pretrained YOLO model (downloaded automatically on first use)."""
    return YOLO(weights)


def detect_frame(model, frame, conf=0.25, imgsz=960, device=None):
    """Detect vehicles in one BGR frame.

    Returns a list of (x1, y1, x2, y2, confidence, class_name) in the
    original frame's pixel coordinates.
    """
    r = model.predict(frame, classes=list(VEHICLE_CLASSES), conf=conf,
                      imgsz=imgsz, device=device, verbose=False)[0]
    out = []
    for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(),
                                      r.boxes.conf.tolist(),
                                      r.boxes.cls.int().tolist()):
        out.append((x1, y1, x2, y2, c, VEHICLE_CLASSES[k]))
    return out


if __name__ == "__main__":
    import sys
    import cv2
    img = cv2.imread(sys.argv[1])
    for d in detect_frame(load_model(), img):
        print(d)
