import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Penguin Species Prediction",
    page_icon="🐧",
    layout="centered"
)

# Load files from the same folder as app.py (no machine-specific paths)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

@st.cache_resource
def load_model_and_scaler():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

st.title("🐧 Penguin Species Prediction Using KNN")
st.write("Enter the penguin measurements below, then click Predict Species.")

if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error(
        "Model files not found. Run train.py first to create "
        "knn_model.pkl and scaler.pkl, then keep them beside app.py."
    )
    st.stop()

model, scaler = load_model_and_scaler()

st.subheader("Penguin Measurements")

bill_length = st.number_input(
    "Bill Length (mm)", min_value=0.0, value=45.0, step=0.1
)
bill_depth = st.number_input(
    "Bill Depth (mm)", min_value=0.0, value=15.0, step=0.1
)
flipper_length = st.number_input(
    "Flipper Length (mm)", min_value=0.0, value=215.0, step=1.0
)
body_mass = st.number_input(
    "Body Mass (g)", min_value=0.0, value=5000.0, step=10.0
)

if st.button("Predict Species", type="primary"):
    user_input = pd.DataFrame([{
        "bill_length_mm": bill_length,
        "bill_depth_mm": bill_depth,
        "flipper_length_mm": flipper_length,
        "body_mass_g": body_mass
    }])

    # Use the exact scaler fitted during training
    user_input_scaled = scaler.transform(user_input)
    predicted_species = model.predict(user_input_scaled)[0]

    st.success(f"Predicted Penguin Species: {predicted_species}")
