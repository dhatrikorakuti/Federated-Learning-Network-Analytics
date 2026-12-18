from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from federated_learning import predict_resource_allocation


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "global_model.npz"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
PREDICTIONS_PATH = ARTIFACT_DIR / "predictions.csv"

st.set_page_config(page_title="5G Resource Allocation", layout="wide")
st.title("5G Network Resource Allocation")
st.caption("A lightweight three-client Flower federated-learning demo.")

if not all(path.exists() for path in (MODEL_PATH, METRICS_PATH, PREDICTIONS_PATH)):
    st.warning("Model artifacts are missing. Train the models before opening the predictor.")
    st.code("python federated_learning.py\nstreamlit run app.py", language="powershell")
    st.stop()


@st.cache_resource
def load_model() -> tuple[np.ndarray, list[str]]:
    with np.load(MODEL_PATH, allow_pickle=False) as model:
        return model["weights"].copy(), model["categories"].tolist()


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS_PATH)


weights, applications = load_model()
summary = load_metrics()

st.subheader("Predict resource allocation")
st.write("Enter the current network measurements. Bandwidth values are in Mbps.")
with st.form("prediction_form"):
    first, second = st.columns(2)
    with first:
        application_type = st.selectbox("Application type", applications)
        signal_strength = st.slider(
            "Signal strength (dBm)", min_value=-125, max_value=-40, value=-80
        )
        latency = st.slider("Latency (ms)", min_value=0, max_value=150, value=30)
    with second:
        required_bandwidth = st.number_input(
            "Required bandwidth (Mbps)",
            min_value=0.0,
            max_value=20.0,
            value=1.0,
            step=0.1,
        )
        allocated_bandwidth = st.number_input(
            "Allocated bandwidth (Mbps)",
            min_value=0.0,
            max_value=22.0,
            value=1.0,
            step=0.1,
        )
    submitted = st.form_submit_button("Predict allocation", type="primary")

if submitted:
    request = pd.DataFrame(
        [
            {
                "Application_Type": application_type,
                "Signal_Strength": signal_strength,
                "Latency": latency,
                "Required_Bandwidth": required_bandwidth,
                "Allocated_Bandwidth": allocated_bandwidth,
            }
        ]
    )
    prediction = predict_resource_allocation(request, weights, applications)[0]
    st.metric("Predicted resource allocation", f"{prediction:.1f}%")
    st.caption(
        "This is a model estimate from the supplied dataset, not a live network control action."
    )

st.subheader("Held-out model performance")
metrics_frame = pd.DataFrame.from_dict(summary["metrics"], orient="index").rename(
    columns={"R2": "R²"}
)
metrics_frame.index.name = "Model"
st.dataframe(metrics_frame.style.format("{:.3f}"), width="stretch")
st.caption(
    f"Both models were scored on the same {summary['test_rows']} untouched test rows. "
    f"Flower trained {summary['client_count']} clients over {summary['rounds']} rounds; "
    f"client training-row counts: {summary['client_rows']}."
)

predictions = load_predictions()
figure, axes = plt.subplots(1, 2, figsize=(11, 4))
actual = predictions["Actual"].to_numpy()
federated = predictions["Federated"].to_numpy()
lower = min(float(actual.min()), float(federated.min()))
upper = max(float(actual.max()), float(federated.max()))
axes[0].scatter(actual, federated, alpha=0.65, color="#1877b9")
axes[0].plot([lower, upper], [lower, upper], linestyle="--", color="#555555")
axes[0].set(title="Federated: actual vs predicted", xlabel="Actual (%)", ylabel="Predicted (%)")
axes[1].hist(actual - federated, bins=16, color="#2a9d8f", edgecolor="white")
axes[1].axvline(0, color="#555555", linestyle="--")
axes[1].set(title="Federated prediction errors", xlabel="Actual - predicted (%)", ylabel="Rows")
figure.tight_layout()
st.pyplot(figure, width="stretch")
plt.close(figure)

st.subheader("Metric comparison")
left, right = st.columns(2)
with left:
    st.bar_chart(metrics_frame[["MAE", "RMSE"]])
with right:
    st.bar_chart(metrics_frame[["R²"]])
