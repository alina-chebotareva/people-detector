"""Отрисовка боксов и подписей."""

import cv2

def draw_detections(frame, detections):
    """
    Рисует детекции на кадре.
    Одна детекция: ((x1, y1, x2, y2), score, class_name)
    """
    for (x1, y1, x2, y2), score, cls_name in detections:
        # Рамка
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 230, 0), 2)

        # Текст
        label = f"{cls_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

        # Ставим подпись над боксом; если не помещается — внутри
        y_text_bottom = y1 - 6
        if y_text_bottom - th < 0:
            y_text_bottom = y1 + th + 6

        # Подложка под текст
        cv2.rectangle(frame, (int(x1), int(y_text_bottom - th - 4)), (int(x1 + tw + 6), int(y_text_bottom + 2)), (0, 230, 0), -1)

        # Текст
        cv2.putText(frame, label, (int(x1) + 3, int(y_text_bottom)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

    return frame
