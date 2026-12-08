import time
import cv2
import torch
import torch.nn as nn
from hand_utils import create_detector, detect_hand, normalize_landmarks
from hand_utils import draw_hand, draw_text

MODEL_FILE = "gesture_model.pth"
HISTORY_FILE = "history.txt"
HOLD_TIME = 1.0
CONFIDENCE_THRESHOLD = 0.8
HISTORY_SIZE = 5
CAMERA_ID = 0
SPACE, DELETE, ENTER = "ПРОБЕЛ", "УДАЛИТЬ", "ВВОД"


# Архитектура должна ТОЧНО совпадать с train_model.py
class GestureClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(63, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.layers(x)


checkpoint = torch.load(MODEL_FILE)
class_names = checkpoint["classes"]
model = GestureClassifier(len(class_names))
model.load_state_dict(checkpoint["state_dict"])
model.eval()


def predict(features):
    with torch.no_grad():
        outputs = model(torch.tensor(features, dtype=torch.float32).unsqueeze(0))
        probs = torch.softmax(outputs, dim=1)[0]
    index = int(probs.argmax())
    return class_names[index], float(probs[index])


def apply_gesture(gesture, text, history):
    if gesture == SPACE:
        return text + " "
    if gesture == DELETE:
        return text[:-1]
    if gesture == ENTER:
        if text.strip():
            history.append(text)
            with open(HISTORY_FILE, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        return ""
    return text + gesture


detector = create_detector()
camera = cv2.VideoCapture(CAMERA_ID)
start_time = time.monotonic()
text = ""
history = []
held_gesture = None
held_since = 0.0
fired = False

while True:
    ok, frame = camera.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    now = time.monotonic()
    timestamp_ms = int((now - start_time) * 1000)
    points, handedness = detect_hand(detector, frame, timestamp_ms)

    gesture, confidence = None, 0.0
    if points is not None:
        draw_hand(frame, points)
        features = normalize_landmarks(points, handedness)
        gesture, confidence = predict(features)
        # Неуверенные ответы сети не учитываем
        if confidence < CONFIDENCE_THRESHOLD:
            gesture = None

    # Логика удержания жеста
    if gesture != held_gesture:
        held_gesture = gesture
        held_since = now
        fired = False
    elif gesture is not None and not fired:
        if now - held_since >= HOLD_TIME:
            text = apply_gesture(gesture, text, history)
            fired = True

    if held_gesture is not None and not fired:
        progress = min((now - held_since) / HOLD_TIME, 1.0)
        cv2.rectangle(frame, (10, 60), (10 + int(200 * progress), 75),
                      (0, 200, 0), -1)
        cv2.rectangle(frame, (10, 60), (210, 75), (255, 255, 255), 1)

    if gesture is not None:
        draw_text(frame, f"Жест: {gesture} ({confidence:.0%})",
                  (10, 15), 28)
    else:
        draw_text(frame, "Жест не распознан", (10, 15), 28,
                  (180, 180, 180))

    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 60), (frame.shape[1], h), (0, 0, 0), -1)
    draw_text(frame, text + "|", (10, h - 50), 36)

    y = 90
    draw_text(frame, "История:", (10, y), 22, (255, 220, 120))
    for line in history[-HISTORY_SIZE:]:
        y += 26
        draw_text(frame, line, (10, y), 22, (255, 220, 120))

    cv2.imshow("Gesture keyboard", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()
