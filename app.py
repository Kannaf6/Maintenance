from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import joblib
import plotly.express as px

from src.data_utils import (
    COLUMNS, FEATURE_COLS, WINDOW_SIZE, load_cmapss, make_test_windows
)

st.set_page_config(page_title="Predictive Maintenance AI", page_icon="🛠️", layout="wide")
st.title("🛠️ AI-Based Predictive Maintenance System")
st.caption("LSTM-based Remaining Useful Life (RUL) estimation | NASA C-MAPSS FD001")

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("models/rul_lstm.keras")
    scaler = joblib.load("models/scaler.joblib")
    return model, scaler

model_path = Path("models/rul_lstm.keras")
scaler_path = Path("models/scaler.joblib")
if not model_path.exists() or not scaler_path.exists():
    st.error("Trained model not found. First run `python download_data.py` and `python train.py`.")
    st.stop()

model, scaler = load_artifacts()

st.sidebar.header("Input source")
source = st.sidebar.radio("Choose engine data", ["NASA test dataset", "Upload sensor history CSV"])

if source == "NASA test dataset":
    try:
        _, test_df, _ = load_cmapss()
    except Exception as exc:
        st.error(str(exc))
        st.stop()
    unit = st.sidebar.selectbox("Select engine ID", sorted(test_df.unit.unique()))
    selected = test_df[test_df.unit == unit].sort_values("cycle").copy()
else:
    upload = st.sidebar.file_uploader("Upload CSV with 26 raw columns (no header)", type=["csv"])
    if upload is None:
        st.info("Upload one engine's chronological sensor history as a 26-column CSV.")
        st.stop()
    selected = pd.read_csv(upload, header=None).iloc[:, :26]
    selected.columns = COLUMNS
    selected = selected.sort_values("cycle")
    unit = int(selected.unit.iloc[-1])

if len(selected) == 0:
    st.warning("No sensor rows found for this engine.")
    st.stop()

values = scaler.transform(selected[FEATURE_COLS])
if len(values) >= WINDOW_SIZE:
    sequence = values[-WINDOW_SIZE:]
else:
    padding = np.repeat(values[:1], WINDOW_SIZE-len(values), axis=0)
    sequence = np.vstack([padding, values])
predicted_rul = max(0.0, float(model.predict(sequence[np.newaxis, ...], verbose=0)[0, 0]))

if predicted_rul <= 20:
    status, color, advice = "Critical", "red", "Schedule an immediate expert inspection."
elif predicted_rul <= 50:
    status, color, advice = "Warning", "orange", "Plan preventive maintenance and increase monitoring."
else:
    status, color, advice = "Normal", "green", "Continue routine monitoring and scheduled maintenance."

a, b, c = st.columns(3)
a.metric("Engine ID", int(unit))
b.metric("Predicted remaining useful life", f"{predicted_rul:.1f} cycles")
c.metric("Health category", status)

st.markdown(f"### Maintenance guidance: :{color}[{status}]")
st.write(advice)
st.caption("Thresholds are illustrative project rules, not certified maintenance limits.")

st.subheader("Sensor history")
sensor_options = [c for c in FEATURE_COLS if c.startswith("sensor_")]
chosen = st.selectbox("Sensor to visualize", sensor_options, index=2)
fig = px.line(selected, x="cycle", y=chosen, title=f"{chosen} over operating cycles")
st.plotly_chart(fig, use_container_width=True)

with st.expander("View latest sensor records"):
    st.dataframe(selected.tail(10), use_container_width=True)

st.info(
    "Research prototype only. NASA C-MAPSS contains simulated turbofan-engine data. "
    "Do not use these predictions as the basis for real aircraft maintenance or safety decisions."
)
