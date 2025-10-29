import argparse
from pathlib import Path
import cv2

from detection import load_model, detect_people
from viz import draw_detections


def parse_args():
    p = argparse.ArgumentParser(description="Детекция людей на видео и сохранение результата.")
    p.add_argument("--input", required=True, help="Путь к входному видео")
    p.add_argument("--output", default="out.mp4", help="Путь к выходному видео")
    p.add_argument("--weights", default="yolov8n.pt", help="Файл весов YOLO")
    p.add_argument("--conf", type=float, default=0.25, help="Порог уверенности детекции")
    p.add_argument("--iou", type=float, default=0.5, help="IoU-порог для NMS")
    return p.parse_args()


def main():
    a = parse_args()
    inp = Path(a.input)


    cap = cv2.VideoCapture(str(inp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {inp}")

    # Параметры выходного видео
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(a.output, fourcc, fps, (w, h))

    # Загружаем модель
    model = load_model(weights=a.weights, conf=a.conf, iou=a.iou)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Детекция людей
            dets = detect_people(model, frame)

            # Отрисовка и запись
            frame = draw_detections(frame, dets)
            out.write(frame)
    finally:
        cap.release()
        out.release()

    print(f"Saved: {a.output}")


if __name__ == "__main__":
    main()
