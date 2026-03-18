import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# -----------------------------
# LOAD MODEL + FILES
# -----------------------------
model = load_model("autoencoder.h5", compile=False)
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("columns.pkl")

st.title("🚨 Intrusion Detection System (Autoencoder)")
st.write("Detect anomalous network activity using reconstruction error")

# -----------------------------
# SESSION STATE INIT
# -----------------------------
if "data" not in st.session_state:
    st.session_state.data = None

# -----------------------------
# FILE INPUT
# -----------------------------
uploaded_file = st.file_uploader("Upload CSV file")

if uploaded_file is not None:
    st.session_state.data = pd.read_csv(uploaded_file)

if st.button("Use Demo Data"):
    st.session_state.data = pd.read_csv("sample_data.csv")

# -----------------------------
# IF DATA EXISTS
# -----------------------------
if st.session_state.data is not None:

    data = st.session_state.data.copy()

    st.subheader("📊 Data Preview")
    st.dataframe(data.head())

    # -----------------------------
    # RUN DETECTION
    # -----------------------------
    if st.button("Run Detection"):

        # -----------------------------
        # PREPROCESSING (MATCH TRAINING)
        # -----------------------------
        data_proc = pd.get_dummies(data)

        # Align columns (CRITICAL)
        data_proc = data_proc.reindex(columns=feature_columns, fill_value=0)

        # Scale
        data_scaled = scaler.transform(data_proc)

        # -----------------------------
        # PREDICTION
        # -----------------------------
        reconstructions = model.predict(data_scaled)
        mse = np.mean((data_scaled - reconstructions) ** 2, axis=1)

        threshold = np.percentile(mse, 85)
        preds = mse > threshold

        # -----------------------------
        # RESULTS
        # -----------------------------
        total_anomalies = int(preds.sum())
        total_normal = int(len(preds) - total_anomalies)

        st.subheader("📌 Results Summary")
        st.success(f"⚠️ Anomalies Detected: {total_anomalies}")
        st.success(f"✅ Normal Records: {total_normal}")

        # -----------------------------
        # RESULTS TABLE
        # -----------------------------
        results = pd.DataFrame({
            "Reconstruction Error": mse,
            "Anomaly": preds
        })

        st.subheader("📋 Sample Results")
        st.dataframe(results.head(20))

        # -----------------------------
        # ERROR DISTRIBUTION GRAPH
        # -----------------------------
        st.subheader("📊 Reconstruction Error Distribution")

        fig, ax = plt.subplots()
        ax.hist(mse, bins=50)
        ax.axvline(threshold, linestyle='--')
        ax.set_xlabel("Reconstruction Error")
        ax.set_ylabel("Frequency")
        ax.set_title("Error Distribution (Threshold Line)")

        st.pyplot(fig)

        # -----------------------------
        # SHOW ONLY ANOMALIES
        # -----------------------------
        if st.checkbox("Show only anomalies"):
            st.subheader("⚠️ Detected Anomalies")
            st.dataframe(results[results["Anomaly"] == True])