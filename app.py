import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "./sentiment_model"


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    print("LABEL MAPPING:", model.config.id2label)

    return tokenizer, model

tokenizer, model = load_model()


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦"
)


st.title(
    "🐦 Twitter Sentiment Analysis"
)

st.write(
    "Enter a tweet and BERT will predict its sentiment."
)


# ============================================================
# TEXT INPUT
# ============================================================

tweet = st.text_area(
    "Enter Tweet",
    placeholder="Example: I really love this product!"
)


# ============================================================
# PREDICT
# ============================================================

if st.button("Predict Sentiment"):

    if tweet.strip() == "":

        st.warning(
            "Please enter a tweet."
        )

    else:

        inputs = tokenizer(
            tweet,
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


        # ====================================================
        # DISPLAY RESULT
        # ====================================================

        st.subheader(
            "Prediction"
        )

        if sentiment == "Positive":

            st.success(
                f"Positive 😊 — {confidence * 100:.2f}%"
            )

        elif sentiment == "Negative":

            st.error(
                f"Negative 😞 — {confidence * 100:.2f}%"
            )

        else:

            st.info(
                f"Neutral 😐 — {confidence * 100:.2f}%"
            )