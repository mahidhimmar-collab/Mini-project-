import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------

st.set_page_config(
    page_title="Smart Crop Recommendation",
    page_icon="🌾",
    layout="wide"
)

# ---------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------

dt_model = joblib.load("models/decision_tree.pkl")
svm_model = joblib.load("models/svm.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("🌾 Smart Crop Recommendation System")

st.write(
    "Enter soil and environmental conditions to predict "
    "the most suitable crop."
)

st.divider()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.header("⚙️ Model Selection")

model_name = st.sidebar.selectbox(
    "Select Machine Learning Model",
    ["SVM", "Decision Tree"]
)

# ---------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------

st.subheader("🌱 Enter Soil & Weather Information")

col1, col2, col3 = st.columns(3)

with col1:
    N = st.number_input(
        "Nitrogen (N)",
        min_value=0.0,
        max_value=200.0,
        value=90.0
    )

    P = st.number_input(
        "Phosphorus (P)",
        min_value=0.0,
        max_value=200.0,
        value=40.0
    )

    K = st.number_input(
        "Potassium (K)",
        min_value=0.0,
        max_value=250.0,
        value=40.0
    )

with col2:
    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        value=25.0
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

with col3:
    ph = st.number_input(
        "Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=500.0,
        value=200.0
    )

# ---------------------------------------------------
# INPUT DATAFRAME
# ---------------------------------------------------

input_data = pd.DataFrame({
    "N": [N],
    "P": [P],
    "K": [K],
    "temperature": [temperature],
    "humidity": [humidity],
    "ph": [ph],
    "rainfall": [rainfall]
})

# ---------------------------------------------------
# SHOW INPUT
# ---------------------------------------------------

with st.expander("📊 View Input Data"):
    st.dataframe(input_data)

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if st.button(
    "🔍 Recommend Crop",
    type="primary",
    use_container_width=True
):

    if model_name == "SVM":

        input_scaled = scaler.transform(input_data)

        prediction = svm_model.predict(input_scaled)

    else:

        prediction = dt_model.predict(input_data)

    # Convert encoded value to crop name
    crop_name = label_encoder.inverse_transform(prediction)[0]

    st.success(
        f"🌾 Recommended Crop: **{crop_name.upper()}**"
    )

    st.balloons()

# ---------------------------------------------------
# INFORMATION
# ---------------------------------------------------

st.divider()

st.subheader("📌 Project Information")

st.write("""
This project uses Machine Learning to recommend a suitable
crop based on soil nutrients and environmental conditions.

### Input Features

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

### Machine Learning Algorithms

- Decision Tree
- Support Vector Machine (SVM)

The original Kaggle dataset is designed for crop recommendation
using these agricultural and environmental parameters.
""")