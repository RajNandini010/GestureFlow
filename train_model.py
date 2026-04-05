"""
Train Model (Works for Alphabet OR Digits)
"""

import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

print("="*60)
print("Training Model")
print("="*60)

# ================= SELECT DATASET =================
# 🔁 CHANGE THIS LINE

#DATA_FILE = "alphabet_data.csv"
DATA_FILE = "digits_data.csv"

# ================= LOAD DATA =================
df = pd.read_csv(DATA_FILE)

# Remove weak classes (<2 samples)
counts = df["label"].value_counts()
valid_classes = counts[counts >= 2].index
df = df[df["label"].isin(valid_classes)]

X = df.drop("label", axis=1).values
y = df["label"].astype(str).values

print("📊 Total samples:", len(X))

# ================= SCALE =================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ================= ENCODE =================
le = LabelEncoder()
y = le.fit_transform(y)

num_classes = len(le.classes_)
print("📊 Classes:", le.classes_)

# ================= SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ================= MODEL =================
model = Sequential([
    Input(shape=(63,)),

    Dense(512, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.2),

    Dense(num_classes, activation="softmax")
])

# ================= COMPILE =================
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ================= CALLBACKS =================
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6
)

# ================= TRAIN =================
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# ================= EVALUATE =================
loss, acc = model.evaluate(X_test, y_test)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

# ================= SAVE =================

# 🔁 AUTO NAME BASED ON DATASET
if "alphabet" in DATA_FILE:
    model.save("alphabet_model.keras")
    np.save("alphabet_classes.npy", le.classes_)
    joblib.dump(scaler, "alphabet_scaler.pkl")

    print("\n📁 Saved Alphabet Model")

elif "digits" in DATA_FILE:
    model.save("digits_model.keras")
    np.save("digits_classes.npy", le.classes_)
    joblib.dump(scaler, "digits_scaler.pkl")

    print("\n📁 Saved Digits Model")

else:
    model.save("asl_model.keras")
    np.save("classes.npy", le.classes_)
    joblib.dump(scaler, "scaler.pkl")

    print("\n📁 Saved Generic Model")