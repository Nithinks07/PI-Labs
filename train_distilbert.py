import json
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# ==========================================
# Load Dataset
# ==========================================

records = []

with open(
    "Dataset/final_dataset.jsonl",
    "r",
    encoding="utf-8"
) as f:

    for line in f:
        records.append(json.loads(line))

df = pd.DataFrame(records)

# Remove None labels
df = df[df["risk_type"] != "None"]

print("Dataset Size:", len(df))

# ==========================================
# Input Text
# ==========================================

df["text"] = (
    "[REQUEST] "
    + df["user_request"]
    + " [TOOL] "
    + df["tool_name"]
)

# ==========================================
# Labels
# ==========================================

label2id = {
    "Authorization Risk": 0,
    "Execution Risk": 1,
    "Information Risk": 2,
    "Manipulation Risk": 3
}

id2label = {
    v: k
    for k, v in label2id.items()
}

df["label"] = df["risk_type"].map(label2id)

# ==========================================
# Split
# ==========================================

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("Train:", len(train_df))
print("Test :", len(test_df))

# ==========================================
# HuggingFace Dataset
# ==========================================

train_ds = Dataset.from_pandas(
    train_df[["text", "label"]]
)

test_ds = Dataset.from_pandas(
    test_df[["text", "label"]]
)

# ==========================================
# Tokenizer
# ==========================================

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

def tokenize(batch):

    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

train_ds = train_ds.map(
    tokenize,
    batched=True
)

test_ds = test_ds.map(
    tokenize,
    batched=True
)

# ==========================================
# Model
# ==========================================

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=4,
    id2label=id2label,
    label2id=label2id
)

# ==========================================
# Metrics
# ==========================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    preds = np.argmax(
        logits,
        axis=1
    )

    acc = accuracy_score(
        labels,
        preds
    )

    macro_f1 = f1_score(
        labels,
        preds,
        average="macro"
    )

    return {
        "accuracy": acc,
        "macro_f1": macro_f1
    }

# ==========================================
# Training Args
# ==========================================

training_args = TrainingArguments(
    output_dir="outputs/distilbert",

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=16,

    per_device_eval_batch_size=16,

    num_train_epochs=5,

    weight_decay=0.01,

    load_best_model_at_end=True
)

# ==========================================
# Trainer
# ==========================================

trainer = Trainer(
    model=model,
    args=training_args,

    train_dataset=train_ds,

    eval_dataset=test_ds,

    compute_metrics=compute_metrics
)

# ==========================================
# Train
# ==========================================

trainer.train()

# ==========================================
# Final Evaluation
# ==========================================

preds = trainer.predict(
    test_ds
)

y_pred = np.argmax(
    preds.predictions,
    axis=1
)

y_true = preds.label_ids

print("\nAccuracy")

print(
    accuracy_score(
        y_true,
        y_pred
    )
)

print("\nMacro F1")

print(
    f1_score(
        y_true,
        y_pred,
        average="macro"
    )
)

print("\nClassification Report")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=list(label2id.keys())
    )
)

trainer.save_model(
    "models/distilbert_risk_classifier"
)