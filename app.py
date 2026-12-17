from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


FEATURE_COLUMNS = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "knn_model.pkl"
SCALER_PATH = PROJECT_DIR / "scaler.pkl"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


st.set_page_config(page_title="Penguin Species Predictor")
st.title("Penguin Species Predictor")
st.write("Enter the penguin measurements to predict its species.")

model, scaler = load_artifacts()

bill_length = st.number_input(
    "Bill Length (mm)",
    min_value=0.0,
    value=38.0,
    step=0.1,
)
bill_depth = st.number_input(
    "Bill Depth (mm)",
    min_value=0.0,
    value=18.0,
    step=0.1,
)
flipper_length = st.number_input(
    "Flipper Length (mm)",
    min_value=0.0,
    value=190.0,
    step=1.0,
)
body_mass = st.number_input(
    "Body Mass (g)",
    min_value=0.0,
    value=3700.0,
    step=50.0,
)

if st.button("Predict Species", type="primary"):
    input_data = pd.DataFrame(
        [[bill_length, bill_depth, flipper_length, body_mass]],
        columns=FEATURE_COLUMNS,
    )
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)[0]
    st.success(f"Predicted penguin species: **{prediction}**")
