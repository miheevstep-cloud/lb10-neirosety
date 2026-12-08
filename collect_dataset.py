import os
import csv
import time
import cv2
from hand_utils import create_detector, detect_hand, normalize_landmarks
from hand_utils import draw_hand, draw_text

GESTURES = ["А", "Б", "В", "Г", "Е", "ПРОБЕЛ", "УДАЛИТЬ", "ВВОД"]
PERSON = "micheev"
SERIES_SIZE = 100
DATASET_FILE = "gestures.csv"
CAMERA_ID = 0
KEYS = "12345678"

if not os.path.exists(DATASET_FILE):
    with open(DATASET_FILE, "w", newline="", encoding="utf-8") as f:
        header = ["label", "person"] + [f"f{i}" for i in range(63)]
        csv.writer(f).writerow(header)

counts = {g: 0 for g in GESTURES}
detector = create_detector()
camera = cv2.VideoCapture(CAMERA_ID)
start_time = time.monotonic()
current = None
recorded = 0

with open(DATASET_FILE, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        timestamp_ms = int((time.monotonic() - start_time) * 1000)
        points, handedness = detect_hand(detector, frame, timestamp_ms)

        if points is not None:
            draw_hand(frame, points)
            if current is not None:
                features = normalize_landmarks(points, handedness)
                writer.writerow([current, PERSON] + features.tolist())
                counts[current] += 1
                recorded += 1
                if recorded >= SERIES_SIZE:
                    current = None
                    recorded = 0

        # всё, что ниже, выполняется на КАЖДОМ кадре (даже если руки нет)
        if current is None:
            draw_text(frame, "Нажмите 1-8 для записи жеста, Esc - выход",
                      (10, 10), 24)
        else:
            draw_text(frame, f"Запись: {current} {recorded}/{SERIES_SIZE}",
                      (10, 10), 28, (255, 80, 80))
        y = 50
        for i, g in enumerate(GESTURES):
            draw_text(frame, f"{i + 1}: {g} - {counts[g]}", (10, y), 22)
            y += 26

        cv2.imshow("Gesture dataset", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if current is None and key != 255 and chr(key) in KEYS:
            index = KEYS.index(chr(key))
            if index < len(GESTURES):
                current = GESTURES[index]
                recorded = 0

camera.release()
cv2.destroyAllWindows()
print("Записано за сеанс:", counts)
