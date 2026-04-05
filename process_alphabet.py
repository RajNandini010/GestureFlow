"""
Process Alphabet Dataset (A–Z)
Creates: alphabet_data.csv
"""

import cv2
import mediapipe as mp
import pandas as pd
import os
from tqdm import tqdm

print("="*60)
print("Processing ALPHABET Dataset (A-Z)")
print("="*60)

DATA_DIR = "C:/Users/RAJ NANDINI/Desktop/aslNEW/alphabet_data/asl_alphabet_train"
OUTPUT_FILE = "alphabet_data.csv"

MAX_IMAGES_PER_CLASS = 500
IMG_SIZE = 320

if not os.path.exists(DATA_DIR):
    print("❌ Path not found:", DATA_DIR)
    exit()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

data = []
labels = []

class_folders = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
])

print(f"📂 Found {len(class_folders)} classes")

for class_name in class_folders:

    # Skip unwanted classes
    if class_name.lower() in ["del", "space"]:
        continue

    class_path = os.path.join(DATA_DIR, class_name)

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp"))
    ]

    images = images[:MAX_IMAGES_PER_CLASS]

    count = 0

    for img_name in tqdm(images, desc=class_name):

        img_path = os.path.join(class_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            data.append(landmarks)
            labels.append(str(class_name))
            count += 1

    print(f"  ✅ {class_name}: {count} samples")

hands.close()

df = pd.DataFrame(data)
df["label"] = labels

df.to_csv(OUTPUT_FILE, index=False)

print("\n🎉 Alphabet dataset ready!")
print("📁 Saved:", OUTPUT_FILE)
print("📊 Total samples:", len(labels))