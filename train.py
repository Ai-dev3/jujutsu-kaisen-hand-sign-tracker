import csv
from collections import Counter
from pathlib import Path

import joblib
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from camera_basics import csv_header, expected_hand_count
from find_camera import labels as configured_labels

root = Path(__file__).resolve().parent

# X holds the measurements. y holds the correct sign for each row.
X, y = [], []
with (root / "data" / "sample.csv").open(newline="") as file:
    reader = csv.reader(file)
    header = next(reader, None)
    if header != csv_header:
        raise SystemExit("sample.csv has an incompatible feature header.")

    skipped = 0
    for line, row in enumerate(reader, start=2):
        if len(row) != len(csv_header):
            raise ValueError(f"CSV line {line}: expected {len(csv_header)} columns")
        label = row[0]
        hand_count = int(row[1]) + int(row[65])
        # Keep legacy one-hand rows on disk, but exclude invalid labels or poses.
        if label not in configured_labels.values() or hand_count != expected_hand_count(label):
            skipped += 1
            continue
        y.append(label)
        X.append([float(value) for value in row[1:]])

if skipped:
    print(f"Skipped {skipped} samples with an obsolete label or wrong hand count.")

counts = Counter(y)
missing = [label for label in configured_labels.values() if counts[label] < 4]
if missing:
    raise SystemExit("Collect at least four valid samples for: " + ", ".join(missing))

# Hold out a quarter of each class for evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Each row shows what happened to examples of one actual sign.
labels = sorted(set(y))
matrix = confusion_matrix(y_test, predictions, labels=labels)
print("Predicted columns:", " | ".join(labels))
for label, counts in zip(labels, matrix):
    print(f"Actual {label:18} {counts.tolist()}")

correct = sum(guess == answer for guess, answer in zip(predictions, y_test))
print(f"Correct: {correct}/{len(y_test)}")

# Fit on all valid examples for the live version after evaluation.
model.fit(X, y)
model_path = root / "Models" / "sign_classifier.joblib"
model_path.parent.mkdir(exist_ok=True)
joblib.dump(model, model_path)
print("Saved:", model_path)