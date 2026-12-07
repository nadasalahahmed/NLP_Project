
import streamlit as st
import joblib
import json
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

# Page configuration
st.set_page_config(
    page_title="Arabic Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

# Load model and metrics
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

with open(METRICS_PATH, "r") as file:
    metrics = json.load(file)

# Sentiment mapping
sentiment_labels = {
    0: "Negative",
    1: "Positive"
}

# Application title
st.title("💬 Arabic Sentiment Analysis")

st.write(
    "Analyze Arabic reviews using Machine Learning "
    "and Natural Language Processing."
)

st.divider()

# Model performance
st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Accuracy",
    f"{metrics['accuracy']:.2%}"
)

col2.metric(
    "Macro F1",
    f"{metrics['macro_f1']:.2%}"
)

st.divider()

# User input
st.subheader("✍️ Analyze Your Review")

review = st.text_area(
    "Enter an Arabic review:",
    placeholder="اكتب تجربتك هنا...",
    height=120
)

# Analyze button
if st.button("Analyze Sentiment", use_container_width=True):

    if review.strip():

        # Predict sentiment
        prediction = int(model.predict([review])[0])

        # Get prediction probabilities
        probabilities = model.predict_proba([review])[0]

        # Get confidence of predicted class
        confidence = max(probabilities)

        sentiment = sentiment_labels[prediction]

        st.divider()

        st.subheader("Prediction Result")

        if sentiment == "Positive":
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2%}"
        )

        st.progress(float(confidence))

        # Display probability for each class
        st.subheader("Sentiment Probabilities")

        probability_data = pd.DataFrame({
            "Sentiment": [
                sentiment_labels[int(c)]
                for c in model.classes_
            ],
            "Probability": probabilities
        })

        probability_data = probability_data.set_index(
            "Sentiment"
        )

        st.bar_chart(probability_data)

    else:
        st.warning("Please enter an Arabic review.")
