
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# 1. Settings
MODEL_NAME = "bert-base-uncased"
MODEL_PATH = "./sentiment_model_3000"

LABEL_MAP = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2
}

# 2. Load datasets
train_df = pd.read_csv("twitter_training.csv", header=None)
val_df = pd.read_csv("twitter_validation.csv", header=None)

train_df.columns = ["id", "entity", "sentiment", "text"]
val_df.columns = ["id", "entity", "sentiment", "text"]

# 3. Clean data
for df in [train_df, val_df]:
    df.dropna(subset=["text", "sentiment"], inplace=True)
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()
    df.drop(df[df["text"] == ""].index, inplace=True)
    df.drop(df[~df["sentiment"].isin(LABEL_MAP)].index, inplace=True)

# 4. Select balanced 3000 training samples
train_df = (
    train_df.groupby("sentiment", group_keys=False)
    .sample(n=1000, random_state=42)
    .reset_index(drop=True)
)

val_df = val_df.reset_index(drop=True)

train_df["label"] = train_df["sentiment"].map(LABEL_MAP)
val_df["label"] = val_df["sentiment"].map(LABEL_MAP)

print("Training samples:", len(train_df))
print(train_df["sentiment"].value_counts())
print("Validation samples:", len(val_df))

# 5. Convert to Hugging Face datasets
train_dataset = Dataset.from_pandas(
    train_df[["text", "label"]], preserve_index=False
)
val_dataset = Dataset.from_pandas(
    val_df[["text", "label"]], preserve_index=False
)

# 6. Tokenization
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=64
    )

train_dataset = train_dataset.map(
    tokenize_function, batched=True, remove_columns=["text"]
)
val_dataset = val_dataset.map(
    tokenize_function, batched=True, remove_columns=["text"]
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 7. Load BERT model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
    label2id=LABEL_MAP
)

# 8. Evaluation metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# 9. Training settings
training_args = TrainingArguments(
    output_dir="./results_3000",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=100,
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
    dataloader_pin_memory=False,
    use_cpu=True
)

# 10. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)

# 11. Train
print("\nStarting BERT training on CPU...")
trainer.train()

# 12. Evaluate
print("\nEvaluating model...")
results = trainer.evaluate()

predictions = trainer.predict(val_dataset)
predicted_labels = np.argmax(predictions.predictions, axis=1)
actual_labels = val_df["label"].to_numpy()

print("\nClassification Report:")
print(classification_report(
    actual_labels,
    predicted_labels,
    labels=[0, 1, 2],
    target_names=["Negative", "Neutral", "Positive"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(actual_labels, predicted_labels, labels=[0, 1, 2]))

# 13. Save model
trainer.save_model(MODEL_PATH)
tokenizer.save_pretrained(MODEL_PATH)

with open("metrics_3000.txt", "w") as f:
    f.write("Twitter Sentiment Analysis using BERT\n")
    f.write(f"Training samples: {len(train_df)}\n")
    f.write(f"Validation samples: {len(val_df)}\n")
    for key, value in results.items():
        if key.startswith("eval_"):
            f.write(f"{key}: {value}\n")

print("\nModel saved successfully:", MODEL_PATH)
print("Training completed!")
