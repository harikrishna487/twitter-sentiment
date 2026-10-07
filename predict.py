import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_PATH = "./sentiment_model"


print("Loading trained BERT model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

print("Model loaded successfully!")


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_sentiment(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(
            **inputs
        )

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    sentiment = model.config.id2label[
        predicted_class
    ]

    confidence = probabilities[
        0,
        predicted_class
    ].item()

    return sentiment, confidence


# ============================================================
# USER INTERFACE
# ============================================================

print("\n")
print("=" * 60)
print("TWITTER SENTIMENT ANALYSIS")
print("=" * 60)

print("\nType a tweet to predict its sentiment.")
print("Type 'exit' to close.")


while True:

    tweet = input("\nEnter tweet: ")

    if tweet.lower() == "exit":

        print("\nProgram closed.")
        break

    if tweet.strip() == "":
        print("Please enter a tweet.")
        continue

    sentiment, confidence = predict_sentiment(tweet)

    print("\nSentiment:", sentiment)

    print(
        "Confidence:",
        f"{confidence * 100:.2f}%"
    )