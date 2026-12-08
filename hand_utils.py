import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Отключает oneDNN и убирает первое предупреждение
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # Скрывает лишние INFO/WARNING от TensorFlow
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

MODEL_PATH = "hand_landmarker.task"
FONT_PATH = "C:/Windows/Fonts/arial.ttf"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
]


def create_detector():
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return vision.HandLandmarker.create_from_options(options)


def detect_hand(detector, frame, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(mp_image, timestamp_ms)
    if not result.hand_landmarks:
        return None, None
    landmarks = result.hand_landmarks[0]
    points = np.array([[p.x, p.y, p.z] for p in landmarks],
                      dtype=np.float32)
    handedness = result.handedness[0][0].category_name
    return points, handedness


def normalize_landmarks(points, handedness):
    points = points - points[0]
    if handedness == "Left":
        points[:, 0] = -points[:, 0]
    hand_size = np.linalg.norm(points[9, :2])
    if hand_size > 0:
        points = points / hand_size
    return points.flatten()


def draw_hand(frame, points):
    h, w = frame.shape[:2]
    pixels = [(int(x * w), int(y * h)) for x, y, _ in points]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pixels[a], pixels[b], (255, 255, 255), 2)
    for px in pixels:
        cv2.circle(frame, px, 4, (0, 120, 255), -1)


def draw_text(frame, text, position, size=32, color=(255, 255, 255)):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(FONT_PATH, size)
    except OSError:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    frame[:] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
