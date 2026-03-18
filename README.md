# 🚨 Intrusion Detection System (Autoencoder)

Detect anomalous network activity using an autoencoder neural network and reconstruction error thresholding.

## 🧩 The Problem

Modern networks face a constant threat of intrusions — unauthorized access, attacks, and malicious traffic that blend in with normal activity. Traditional rule-based detection systems struggle to catch **unknown or novel attacks** because they rely on pre-defined signatures.

The challenge is to identify **anomalous network connections** from raw traffic data, without knowing in advance what every attack looks like.

## 💡 The Solution

This project uses an **Autoencoder** — an unsupervised deep learning model — to solve this problem:

1. **Train on normal traffic**: The autoencoder learns to compress and reconstruct normal network behavior.
2. **Detect anomalies via reconstruction error**: When the model sees unusual (anomalous) traffic, it struggles to reconstruct it accurately, resulting in a **high Mean Squared Error (MSE)**.
3. **Threshold-based classification**: Records with reconstruction error above the **85th percentile** are flagged as anomalies — no labeled attack data required.

This approach is effective for **zero-day attack detection**, where attack signatures are unknown ahead of time.

## 🚀 Run the App

```bash
python -m streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## 📂 Project Files

| File | Description |
|------|-------------|
| `app.py` | Streamlit web app |
| `autoencoder.h5` | Trained autoencoder model |
| `scaler.pkl` | Fitted StandardScaler |
| `columns.pkl` | Feature column list (for alignment) |
| `sample_data.csv` | Demo network traffic data |

## 🛠️ Requirements

```bash
pip install streamlit tensorflow scikit-learn pandas numpy matplotlib joblib
```

## 🔍 How It Works

1. Upload a CSV of network traffic **or** click **Use Demo Data**
2. Click **Run Detection**
3. The autoencoder reconstructs each record — high reconstruction error = anomaly
4. Threshold is set at the **85th percentile** of reconstruction errors
5. Results include a summary, table, and error distribution histogram

## 📊 Output

- **Anomaly count** and **normal record count**
- **Reconstruction error distribution** plot with threshold line
- Optional filtered view of **anomalous records only**
