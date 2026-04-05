"""
ML Model Comparison for ASL (Alphabet + Digits)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


# ================= FUNCTION =================
def evaluate_models(csv_file, dataset_name):

    print(f"\n===== Processing {dataset_name} Dataset =====")

    df = pd.read_csv(csv_file)

    # Remove weak classes
    counts = df["label"].value_counts()
    df = df[df["label"].isin(counts[counts >= 2].index)]

    X = df.drop("label", axis=1).values
    y = df["label"].astype(str).values

    # Preprocess
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    le = LabelEncoder()
    y = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Models
    models = {
        "LogReg": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel='rbf'),
        "RandomForest": RandomForestClassifier(n_estimators=100)
    }

    results = []

    for name, model in models.items():
        print(f"Training {name}...")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        results.append([dataset_name, name, acc, prec, rec, f1])

    return results


# ================= RUN BOTH DATASETS =================

all_results = []

# Alphabet
all_results += evaluate_models("alphabet_data.csv", "Alphabet")

# Digits
all_results += evaluate_models("digits_data.csv", "Digits")

# ================= ADD DNN RESULTS =================

all_results.append(["Alphabet", "DNN", 0.9953, 0.9953, 0.9953, 0.9953])
all_results.append(["Digits", "DNN", 0.9989, 0.9989, 0.9989, 0.9989])

# ================= CREATE TABLE =================

results_df = pd.DataFrame(all_results, columns=[
    "Dataset", "Model", "Accuracy", "Precision", "Recall", "F1 Score"
])

print("\n===== FINAL RESULTS =====")
print(results_df)

results_df.to_csv("model_comparison_dual.csv", index=False)

# ================= PLOT GRAPH =================

plt.figure(figsize=(10,6))

for dataset in ["Alphabet", "Digits"]:
    subset = results_df[results_df["Dataset"] == dataset]
    plt.plot(subset["Model"], subset["Accuracy"], marker='o', label=dataset)

plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Model Comparison (Alphabet vs Digits)")
plt.legend()

plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("model_comparison_dual.png")
plt.show()