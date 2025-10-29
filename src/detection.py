"""Детекция людей с помощью Ultralytics YOLO."""

from ultralytics import YOLO


def load_model(weights="yolov8n.pt", conf=0.25, iou=0.5):
    """
    Загружает модель YOLO с предобученными весами.
    """
    model = YOLO(weights)
    model.overrides["conf"] = float(conf)
    model.overrides["iou"] = float(iou)
    return model


def _clip_box(x1, y1, x2, y2, w, h):
    """Обрезает координаты бокса, чтобы они не выходили за границы кадра."""
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))
    return x1, y1, x2, y2


def detect_people(model, frame):
    """
    Возвращает список детекций формата:
    [((x1, y1, x2, y2), score, class_name), ...]
    Только класс 'person' (id=0).
    """
    results = model(frame, classes=[0], verbose=False)
    detections = []
    cls_name = getattr(model, "names", {0: "person"}).get(0, "person")
    h, w = frame.shape[:2]
    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            x1, y1, x2, y2 = _clip_box(x1, y1, x2, y2, w, h)
            score = float(b.conf[0].item())
            detections.append(((x1, y1, x2, y2), score, cls_name))
    return detections
