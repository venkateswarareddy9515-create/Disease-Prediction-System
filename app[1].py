import streamlit as st
import pandas as pd
import joblib

st.title("Disease Prediction System")

saved = joblib.load("disease_model.pkl")
model = saved["model"]
features = saved["features"]

symptoms = {}

for feature in features:
    symptoms[feature] = st.checkbox(feature.capitalize())

if st.button("Predict"):
    input_data = pd.DataFrame(
        [[int(symptoms[f]) for f in features]],
        columns=features
    )

    prediction = model.predict(input_data)[0]
    st.success(f"Predicted label: {prediction}")

st.warning("Educational demo only. Not a medical diagnosis.")
