import joblib
import pandas as pd
import streamlit as st

from nlp_core import predict


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("ChatGPT Review Classifier")
st.write("Classifies an English review as **Negative**, **Neutral** or **Positive**.")

text = st.text_area("Enter one review per line",
                    "This app is amazing and helps me study\n"
                    "Worst update, it keeps crashing and wastes my time")

if st.button("Predict"):
    lines = [t.strip() for t in text.splitlines() if t.strip()]
    if not lines:
        st.warning("Please enter some text.")
    else:
        labels, cleaned = predict(load_model(), lines)
        st.dataframe(pd.DataFrame({
            "Review": lines,
            "After preprocessing": cleaned,
            "Predicted category": [lab or "Cannot classify (no known words)" for lab in labels],
        }), hide_index=True)
