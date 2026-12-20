import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "./sentiment_model_3000"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

texts = [
    "I love this product, it is amazing!",
    "I hate this product, it is terrible!",
    "The meeting is scheduled for tomorrow."
]

for text in texts:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=64
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]
    prediction = torch.argmax(probabilities).item()

    print("\nText:", text)
    print("Prediction:", model.config.id2label[prediction])

    for i, probability in enumerate(probabilities):
        label = model.config.id2label[i]
        print(f"{label}: {probability.item() * 100:.2f}%")