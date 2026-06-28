import json
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

import joblib


# ==================================================
# Load JSONL
# ==================================================

records = []

with open(
    "Dataset/final_dataset.jsonl",
    "r",
    encoding="utf-8"
) as f:

    for line in f:
        records.append(json.loads(line))

df = pd.DataFrame(records)
df = df[df["risk_type"] != "None"]

print("Dataset Size:", len(df))

# ==================================================
# Create Input Text
# ==================================================

df["text"] = (
    df["user_request"]
    + " [TOOL] "
    + df["tool_name"]
)

X = df["text"]
y = df["risk_type"] # risk_type or decision

# ==================================================
# Train Test Split
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train:", len(X_train))
print("Test :", len(X_test))

# ==================================================
# Pipeline
# ==================================================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2)
        )
    ),
    (
        "clf",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

# ==================================================
# Train
# ==================================================

print("\nTraining...")

model.fit(X_train, y_train)

# ==================================================
# Predict
# ==================================================

preds = model.predict(X_test)

# ==================================================
# Metrics
# ==================================================

print("\nAccuracy")

print(
    accuracy_score(
        y_test,
        preds
    )
)

print("\nClassification Report")

print(
    classification_report(
        y_test,
        preds
    )
)

print("\nConfusion Matrix")

print(
    confusion_matrix(
        y_test,
        preds
    )
)

# ==================================================
# Save
# ==================================================

joblib.dump(
    model,
    "models/risk_classifier.pkl"
)

print(
    "\nSaved model -> models/risk_classifier.pkl"
)