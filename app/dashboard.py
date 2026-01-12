import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Smart Factory Predictive Maintenance", layout="wide")

st.title("Smart Factory Predictive Maintenance Dashboard")
st.write("Monitor machine health and predict upcoming failures.")

# Load Trained Model
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "models" / "random_forest.pkl")

rf_model = load_model()

# Load Data
@st.cache_resource
def load_data():
    return pd.read_csv(BASE_DIR / "data" / "processed" / "train_labeled.csv")

df = load_data()

# Create timestamp column
df["timestamp"] = pd.to_datetime(df["day"], unit="D") + pd.to_timedelta(df["hour"], unit="h")

# Quick test output
st.write("Data Preview")
st.dataframe(df.head())

# Compute latest risk per machine
latest_per_machine = (
    df.sort_values(["machine_id", "day", "hour"])
      .groupby("machine_id")
      .tail(1)
)

feature_cols = ["temperature", "vibration", "pressure", "power", "degradation"]
X_all = latest_per_machine[feature_cols]
latest_per_machine["risk_prob"] = rf_model.predict_proba(X_all)[:, 1]

# Management Summary Section
st.header("Factory Health Overview")

st.sidebar.subheader("Risk Settings")
risk_threshold = st.sidebar.slider(
    "Failure Risk Alert Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)

high_risk_count = (latest_per_machine["risk_prob"] >= risk_threshold).sum()
avg_risk = latest_per_machine["risk_prob"].mean()

colA, colB = st.columns(2)

colA.metric("High-Risk Machines", int(high_risk_count))
colB.metric("Average Failure Risk", f"{avg_risk*100:.1f}%")

# Maintenance Piority List
st.subheader("Maintenance Priority List (Top Risk Machines)")

priority_df = (
    latest_per_machine[["machine_id", "risk_prob"]]
      .sort_values(by="risk_prob", ascending=False)
      .head(10)
)

priority_df["risk_percent"] = (priority_df["risk_prob"] * 100).round(1)

st.dataframe(
    priority_df[["machine_id", "risk_percent"]],
    use_container_width=True
)

# Risk Distribution Across Machines
st.subheader("Risk Distribution Accross Machines")

st.bar_chart(
    latest_per_machine["risk_prob"]
)

# Machine Selector Dropdown
st.sidebar.header("Machine Selection")

machine_ids = sorted(df["machine_id"].unique())
selected_machine = st.sidebar.selectbox(
    "Select Machine ID",
    machine_ids
)

# Filter data for selected machine
machine_df = df[df["machine_id"] == selected_machine].sort_values(["day", "hour"])

# show current machine status
latest_row = machine_df.iloc[-1]
recent_data = machine_df.sort_values("timestamp").tail(48)

st.subheader(f"Current Status - Machine {selected_machine}")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Temperature", f"{latest_row['temperature']:.2f}")
col2.metric("Vibration", f"{latest_row['vibration']:.2f}")
col3.metric("Pressure", f"{latest_row['pressure']:.2f}")
col4.metric("Power", f"{latest_row['power']:.2f}")

# plot temperature trend
st.subheader("Sensor Trends (Last 48 Hours)")
st.line_chart(
    recent_data.set_index("timestamp")[["temperature", "vibration", "pressure"]]
)

# Predict failure risk
X_latest = latest_row[feature_cols].values.reshape(1, -1)
risk_prob = rf_model.predict_proba(X_latest)[0][1]
st.subheader("Failure Risk (Next 24 hours)")
st.metric("Risk Probability", f"{risk_prob*100:.1f}%")

if risk_prob >= risk_threshold:
    risk_label = "🔴 HIGH RISK"
elif risk_prob >= risk_threshold * 0.6:
    risk_label = "🟠 MEDIUM RISK"
else:
    risk_label = "🟢 LOW RISK"

st.markdown(f"### Current Risk Level: {risk_label}")

# Feature Importance
st.subheader("Why is this machine risky? (Top Factors)")
importances = rf_model.feature_importances_
importance_df = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)
st.dataframe(importance_df, use_container_width=True)
st.bar_chart(
    importance_df.set_index("Feature")
)

# Alert banner
if risk_prob >= risk_threshold:
    st.error("High Risk of Failure - Maintenance Recommended")
else:
    st.success("Machine Operating Normally")




