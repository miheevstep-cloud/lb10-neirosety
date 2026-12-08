import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
import torch
import torch.nn as nn 
import torch.optim as optim 
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report)
DATASET_FILE = "gestures.csv"
MODEL_FILE = "gesture_model.pth"
TRAIN_RATIO = 0.8
TEST_PERSON = None
BATCH_SIZE = 32
EPOCHS = 50 
LEARNING_RATE = 0.001 
DROPOUT = 0.3
torch.manual_seed(42)
np.random.seed(42)
data = pd.read_csv(DATASET_FILE)
print("Примеров по жестам:")
print(data["label"].value_counts())
class_names = sorted(data["label"].unique())
class_to_idx = {name: i for i, name in enumerate(class_names)}
NUM_CLASSES = len(class_names)
feature_columns = [f"f{i}" for i in range(63)]
X = data[feature_columns].values.astype(np.float32)
y = data["label"].map(class_to_idx).values
if TEST_PERSON is None:
    x_train, X_test, Y_train, y_test = train_test_split(
        X, y, train_size=TRAIN_RATIO, stratify=y, random_state=42)
else:
    is_test = (data["person"] == TEST_PERSON).values
    x_train, Y_train = X[~is_test], y[~is_test]
    X_test, y_test = X[is_test], y[is_test]
print(f"Обучающая выборка: {len(x_train)}, тестовая: {len(X_test)}")
train_dataset = TensorDataset(torch.tensor(x_train), torch.tensor(Y_train))
test_dataset= TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                          shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                         shuffle=False)
class GestureClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(63, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.layers(x)
model = GestureClassifier(NUM_CLASSES)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
def evaluate(loader):
    model.eval()
    total_loss, preds, labels = 0.0, [], []
    with torch.no_grad():
        for features, target in loader:
            outputs = model(features)
            total_loss += criterion(outputs, target).item() * len(target)
            preds.extend(outputs.argmax(1).numpy())
            labels.extend(target.numpy())
    loss = total_loss / len(labels)
    return loss, accuracy_score(labels, preds), preds, labels
train_losses, val_losses = [], []
train_accs, val_accs = [], []
best_acc = 0.0
for epoch in range(EPOCHS):
    model.train()
    for features, target in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(features), target)
        loss.backward()
        optimizer.step()
    train_loss, train_acc, _, _ = evaluate(train_loader)
    val_loss, val_acc, _, _ = evaluate(test_loader)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({"state_dict": model.state_dict(),
                    "classes": class_names}, MODEL_FILE)
    print(f"Эпоха {epoch + 1}/{EPOCHS} | "
          f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
          f"val loss={val_loss:.4f} acc={val_acc:.4f}")

print(f"Лучшая точность на тестовой выборке: {best_acc:.4f}")

# ГРАФИКИ ОБУЧЕНИЯ

epochs_range = range(1, EPOCHS + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(epochs_range, train_accs, label="train")
ax1.plot(epochs_range, val_accs, label="val")
ax1.set_title("Accuracy по эпохам")
ax1.set_xlabel("Эпоха")
ax1.legend()
ax2.plot(epochs_range, train_losses, label="train")
ax2.plot(epochs_range, val_losses, label="val")
ax2.set_title("Loss по эпохам")
ax2.set_xlabel("Эпоха")
ax2.legend()
plt.tight_layout()
plt.show()

# ИТОГОВЫЕ МЕТРИКИ ЛУЧШЕЙ МОДЕЛИ

checkpoint = torch.load(MODEL_FILE)
model.load_state_dict(checkpoint["state_dict"])
_, accuracy, preds, labels = evaluate(test_loader)
f1 = f1_score(labels, preds, average="macro")
print(f"Accuracy: {accuracy:.4f}")
print(f"F1-score: {f1:.4f}")
print(classification_report(labels, preds,
                            labels=list(range(NUM_CLASSES)),
                            target_names=class_names, zero_division=0))

# Матрица ошибок: тёмные клетки на диагонали - правильные ответы
cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Предсказанный жест")
plt.ylabel("Истинный жест")
plt.title("Матрица ошибок")
plt.tight_layout()
plt.show()

