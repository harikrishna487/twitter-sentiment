import pandas as pd
import numpy as np

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# TWITTER SENTIMENT ANALYSIS USING BERT
# CPU FRIENDLY VERSION
# ============================================================

print("=" * 60)
print("TWITTER SENTIMENT ANALYSIS USING BERT")
print("=" * 60)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\nLoading training dataset...")

train_df = pd.read_csv(
    "twitter_training.csv",
    header=None,
    encoding="utf-8"
)

train_df.columns = ["id", "entity", "sentiment", "text"]

print("Training shape:", train_df.shape)


print("\nLoading validation dataset...")

val_df = pd.read_csv(
    "twitter_validation.csv",
    header=None,
    encoding="utf-8"
)

val_df.columns = ["id", "entity", "sentiment", "text"]

print("Validation shape:", val_df.shape)


# ============================================================
# 2. CLEAN DATA
# ============================================================

print("\nCleaning data...")

# Remove missing text
train_df = train_df.dropna(subset=["text"])
val_df = val_df.dropna(subset=["text"])

# Convert text to string
train_df["text"] = train_df["text"].astype(str)
val_df["text"] = val_df["text"].astype(str)

# Remove empty text
train_df = train_df[train_df["text"].str.strip() != ""]
val_df = val_df[val_df["text"].str.strip() != ""]


# ============================================================
# 3. KEEP ONLY 3 SENTIMENT CLASSES
# ============================================================

allowed_sentiments = [
    "Negative",
    "Neutral",
    "Positive"
]

train_df = train_df[
    train_df["sentiment"].isin(allowed_sentiments)
]

val_df = val_df[
    val_df["sentiment"].isin(allowed_sentiments)
]


# ============================================================
# 4. BALANCED DATASET
# ============================================================

print("\nCreating balanced training dataset...")

# Number of tweets per class
SAMPLES_PER_CLASS = 500

balanced_train = (
    train_df
    .groupby("sentiment", group_keys=False)
    .sample(
        n=SAMPLES_PER_CLASS,
        random_state=42
    )
)

# Shuffle dataset
balanced_train = balanced_train.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


print("\nBalanced training dataset:")
print(balanced_train["sentiment"].value_counts())

print("\nTotal training samples:",
      len(balanced_train))

print("Validation samples:",
      len(val_df))


# ============================================================
# 5. CONVERT SENTIMENT TO NUMERIC LABEL
# ============================================================

label_map = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2
}

balanced_train["label"] = balanced_train[
    "sentiment"
].map(label_map)

val_df["label"] = val_df[
    "sentiment"
].map(label_map)


# ============================================================
# 6. CREATE HUGGING FACE DATASET
# ============================================================

train_dataset = Dataset.from_pandas(
    balanced_train[["text", "label"]],
    preserve_index=False
)

val_dataset = Dataset.from_pandas(
    val_df[["text", "label"]],
    preserve_index=False
)


# ============================================================
# 7. LOAD BERT TOKENIZER
# ============================================================

print("\nLoading BERT tokenizer...")

MODEL_NAME = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# ============================================================
# 8. TOKENIZATION
# ============================================================

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )


print("\nTokenizing training data...")

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)


print("Tokenizing validation data...")

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True
)


# ============================================================
# 9. LOAD BERT MODEL
# ============================================================

print("\nLoading BERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label={
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    },
    label2id={
        "Negative": 0,
        "Neutral": 1,
        "Positive": 2
    }
)


# ============================================================
# 10. EVALUATION METRICS
# ============================================================

def compute_metrics(eval_pred):

    predictions, labels = eval_pred

    predictions = np.argmax(
        predictions,
        axis=1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# 11. TRAINING SETTINGS
# ============================================================

training_args = TrainingArguments(

    output_dir="./results",

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    num_train_epochs=1,

    weight_decay=0.01,

    logging_steps=50,

    save_total_limit=1,

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    report_to="none",

    dataloader_pin_memory=False
)


# ============================================================
# 12. TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    processing_class=tokenizer,

    compute_metrics=compute_metrics
)


# ============================================================
# 13. START TRAINING
# ============================================================

print("\n" + "=" * 60)
print("BERT TRAINING STARTED")
print("=" * 60)

trainer.train()


# ============================================================
# 14. EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

results = trainer.evaluate()

print("\nEvaluation Results:")

for key, value in results.items():

    if isinstance(value, float):

        print(
            f"{key}: {value:.4f}"
        )

    else:

        print(
            f"{key}: {value}"
        )


# ============================================================
# 15. PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = trainer.predict(
    val_dataset
)

predicted_labels = np.argmax(
    predictions.predictions,
    axis=1
)

actual_labels = val_df["label"].values


# ============================================================
# 16. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    actual_labels,
    predicted_labels,
    target_names=[
        "Negative",
        "Neutral",
        "Positive"
    ],
    zero_division=0
)

print(report)


# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    actual_labels,
    predicted_labels
)

print("\nConfusion Matrix:")
print(cm)


plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=[
        "Negative",
        "Neutral",
        "Positive"
    ],
    yticklabels=[
        "Negative",
        "Neutral",
        "Positive"
    ]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("BERT Twitter Sentiment Analysis")

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png"
)

plt.show()


# ============================================================
# 18. SAVE MODEL
# ============================================================

print("\nSaving trained model...")

trainer.save_model(
    "./sentiment_model"
)

tokenizer.save_pretrained(
    "./sentiment_model"
)


# ============================================================
# 19. SAVE METRICS
# ============================================================

with open(
    "metrics.txt",
    "w"
) as file:

    file.write(
        "Twitter Sentiment Analysis using BERT\n"
    )

    file.write(
        "====================================\n\n"
    )

    file.write(
        f"Training samples: {len(balanced_train)}\n"
    )

    file.write(
        f"Validation samples: {len(val_df)}\n\n"
    )

    file.write(
        f"Accuracy: {results['eval_accuracy']:.4f}\n"
    )

    file.write(
        f"Precision: {results['eval_precision']:.4f}\n"
    )

    file.write(
        f"Recall: {results['eval_recall']:.4f}\n"
    )

    file.write(
        f"F1 Score: {results['eval_f1']:.4f}\n"
    )


# ============================================================
# 20. COMPLETED
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nCreated files/folders:")

print("1. sentiment_model/")
print("2. confusion_matrix.png")
print("3. metrics.txt")

print("\nNext step:")
print("Run predict.py to test new tweets.")