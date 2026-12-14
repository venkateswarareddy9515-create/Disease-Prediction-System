
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🧠",
    layout="wide"
)

# Load model
saved = joblib.load("disease_model.pkl")
model = saved["model"]
features = saved["features"]

# Dark / Light mode
mode = st.sidebar.radio(
    "🌙 Choose Theme",
    ["Dark Mode", "Light Mode"]
)

if mode == "Dark Mode":
    bg_color = "#0e1028"
    text_color = "#ffffff"
    card_color = "#202943"
else:
    bg_color = "#f3f6fb"
    text_color = "#172033"
    card_color = "#ffffff"

# CSS design
st.markdown(f"""
<style>
.stApp {{
    background-color: {bg_color};
    color: {text_color};
}}

h1, h2, h3, p, label {{
    color: {text_color} !important;
}}

div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: {card_color};
    border-radius: 15px;
    padding: 15px;
}}

.stButton button {{
    background: linear-gradient(90deg, #6366f1, #9333ea);
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}}

.stButton button:hover {{
    background: #7c3aed;
    color: white;
}}

</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    "<h1 style='text-align:center;'>🧠 MediPredict AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>AI-Powered Disease Prediction System</p>",
    unsafe_allow_html=True
)

st.divider()

# Instructions
with st.container(border=True):
    st.subheader("🩺 How to Use")
    st.write("1. Search and select your symptoms.")
    st.write("2. Click the Predict Disease button.")
    st.write("3. View the predicted result and confidence score.")

# Symptoms selection
st.subheader("🔍 Select Your Symptoms")

selected_symptoms = st.multiselect(
    "Search and select symptoms:",
    options=features,
    format_func=lambda x: x.replace("_", " ").title(),
    placeholder="Type to search symptoms..."
)

# Disease information
disease_info = {
    "Allergy": {
        "description": "An allergy is a reaction of the immune system to certain substances.",
        "precautions": [
            "Avoid known allergens.",
            "Keep surroundings clean.",
            "Consult a healthcare professional if symptoms continue."
        ],
        "tip": "Avoid exposure to substances that trigger allergic reactions."
    },
    "Common Cold": {
        "description": "The common cold is a viral infection affecting the nose and throat.",
        "precautions": [
            "Take adequate rest.",
            "Drink sufficient fluids.",
            "Maintain hand hygiene."
        ],
        "tip": "Rest and stay hydrated."
    },
    "Flu": {
        "description": "Flu is a contagious respiratory illness caused by influenza viruses.",
        "precautions": [
            "Rest properly.",
            "Drink fluids.",
            "Seek medical advice if symptoms become severe."
        ],
        "tip": "Maintain hygiene and avoid close contact when sick."
    },
    "Migraine": {
        "description": "Migraine is a condition that can cause intense headache and other symptoms.",
        "precautions": [
            "Rest in a quiet room.",
            "Avoid known headache triggers.",
            "Consult a doctor for repeated headaches."
        ],
        "tip": "Maintain regular sleep and hydration."
    }
}

# Prediction
if st.button("🔮 Predict Disease", use_container_width=True):

    if not selected_symptoms:
        st.warning("Please select at least one symptom.")

    else:
        input_data = pd.DataFrame(
            [[int(feature in selected_symptoms)
              for feature in features]],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("🎯 Prediction Result")

        st.success(f"Predicted Disease: {prediction}")

        # Confidence score
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            confidence = max(probabilities) * 100

            st.metric(
                label="📊 Model Confidence",
                value=f"{confidence:.2f}%"
            )

        # Disease information
        info = disease_info.get(
            prediction,
            {
                "description": (
                    "Disease information is not available "
                    "in this demo."
                ),
                "precautions": [
                    "Consult a qualified healthcare professional."
                ],
                "tip": "Seek professional medical advice."
            }
        )

        with st.expander("📖 About This Disease", expanded=True):
            st.write(info["description"])

        with st.expander("💊 Precautions"):
            for precaution in info["precautions"]:
                st.write("•", precaution)

        with st.expander("💡 Health Tips"):
            st.write(info["tip"])

st.divider()

st.warning(
    "⚠️ Educational project only. "
    "This AI prediction is not a medical diagnosis. "
    "Please consult a qualified doctor."
)

st.caption("Developed using Python, Machine Learning and Streamlit.")
