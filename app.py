
import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="centered"
)

# ============================================================
# 2. MODEL PATH
# ============================================================

MODEL_PATH = "./sentiment_model_3000"

# ============================================================
# 3. LOAD TRAINED BERT MODEL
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

    return tokenizer, model


try:
    tokenizer, model = load_model()
    model_loaded = True

except Exception as e:
    model_loaded = False
    st.error(f"Error loading model: {e}")


# ============================================================
# 4. APPLICATION TITLE
# ============================================================

st.title("🐦 Twitter Sentiment Analysis")

st.write(
    "Enter a tweet and BERT will predict its sentiment."
)

st.divider()

# ============================================================
# 5. DISPLAY MODEL LABEL MAPPING
# ============================================================

if model_loaded:

    st.caption(
        f"Model labels: {model.config.id2label}"
    )

# ============================================================
# 6. TEXT INPUT
# ============================================================

tweet = st.text_area(
    "Enter Tweet",
    placeholder="Example: I really love this product!",
    height=120
)

# ============================================================
# 7. PREDICTION
# ============================================================

if st.button("Predict Sentiment", type="primary"):

    if not model_loaded:

        st.error("Model could not be loaded.")

    elif tweet.strip() == "":

        st.warning("Please enter a tweet.")

    else:

        try:

            # Tokenize input text
            inputs = tokenizer(
                tweet,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            )

            # Generate predictions
            with torch.no_grad():

                outputs = model(
                    **inputs
                )

            # Calculate probabilities
            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            # Get predicted class
            predicted_class = torch.argmax(
                probabilities,
                dim=1
            ).item()

            # Get sentiment label
            sentiment = model.config.id2label[
                predicted_class
            ]

            # Get confidence
            confidence = probabilities[
                0,
                predicted_class
            ].item()

            # ====================================================
            # 8. DISPLAY ALL CLASS PROBABILITIES
            # ====================================================

            st.subheader("Prediction Probabilities")

            for i in range(3):

                label = model.config.id2label[i]

                score = probabilities[0, i].item()

                st.write(
                    f"{label}: {score * 100:.2f}%"
                )

                st.progress(score)

            st.divider()

            # ====================================================
            # 9. DISPLAY FINAL RESULT
            # ====================================================

            st.subheader("Final Prediction")

            if sentiment == "Positive":

                st.success(
                    f"Positive 😊 — {confidence * 100:.2f}%"
                )

            elif sentiment == "Negative":

                st.error(
                    f"Negative 😞 — {confidence * 100:.2f}%"
                )

            elif sentiment == "Neutral":

                st.info(
                    f"Neutral 😐 — {confidence * 100:.2f}%"
                )

            else:

                st.warning(
                    f"Unknown label: {sentiment}"
                )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )

# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

st.caption(
    "Project: Twitter Sentiment Analysis using BERT"
)

st.caption(
    "Classes: Negative | Neutral | Positive"
)
