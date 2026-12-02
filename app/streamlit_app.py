"""Interactive demo for the SVR surge-pricing model.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DATA_PATH, FEATURES, MODEL_PATH, RESULTS_DIR
from src.data import load_and_prepare
from src.model import load_model, predict_surge

st.set_page_config(
    page_title="Surge Pricing · SVR",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-title {font-size: 2.6rem; font-weight: 800; margin-bottom: 0;}
    .subtitle {color: #64748b; font-size: 1.1rem; margin-top: 0;}
    .metric-card {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
        padding: 1.4rem; border-radius: 14px; color: white; text-align: center;
    }
    .metric-value {font-size: 2.3rem; font-weight: 800;}
    .metric-label {font-size: 0.95rem; opacity: 0.9;}
    .surge-badge {
        font-size: 3.4rem; font-weight: 900; text-align: center;
        padding: 1rem; border-radius: 16px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data
def get_data():
    return load_and_prepare(DATA_PATH)


def build_features(demand, supply, temp_c, rain, is_weekend):
    return pd.DataFrame(
        [{
            "demand_supply_ratio": demand / supply,
            "rain": int(rain),
            "temp_c": float(temp_c),
            "log_demand": float(np.log1p(demand)),
            "log_supply": float(np.log1p(supply)),
            "is_weekend": int(is_weekend),
        }]
    )[FEATURES]


def surge_color(value: float) -> str:
    if value < 1.05:
        return "#16a34a"
    if value < 1.2:
        return "#d97706"
    return "#dc2626"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<p class="main-title">🚕 Surge Pricing Predictor</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Support Vector Regression (RBF kernel) · '
    'Demand–supply, weather, and calendar signals → surge multiplier</p>',
    unsafe_allow_html=True,
)

try:
    model = get_model()
except Exception as exc:  # pragma: no cover - UI guard
    st.error(f"Model not found. Train it first with `python scripts/train.py`.\n\n{exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar inputs — ranges are derived from the training data so the model is
# never asked to extrapolate far outside what it has seen.
# ---------------------------------------------------------------------------
df_for_ranges = get_data()
demand_min, demand_max = int(df_for_ranges["demand"].min()), int(df_for_ranges["demand"].max())
supply_min, supply_max = int(df_for_ranges["supply"].min()), int(df_for_ranges["supply"].max())
temp_min = float(np.floor(df_for_ranges["temp_c"].min()))
temp_max = float(np.ceil(df_for_ranges["temp_c"].max()))
ratio_min = float(df_for_ranges["demand_supply_ratio"].min())
ratio_max = float(df_for_ranges["demand_supply_ratio"].max())

st.sidebar.header("🎛️ Trip conditions")
demand = st.sidebar.slider("Demand (ride requests)", demand_min, demand_max, min(45, demand_max))
supply = st.sidebar.slider("Supply (available drivers)", supply_min, supply_max, min(12, supply_max))
temp_c = st.sidebar.slider("Temperature (°C)", temp_min, temp_max, 8.0, 0.5)
rain = st.sidebar.toggle("Raining", value=True)
is_weekend = st.sidebar.toggle("Weekend", value=False)

if not (ratio_min <= demand / supply <= ratio_max):
    st.sidebar.warning(
        f"Demand/supply ratio {demand / supply:.2f} is outside the training range "
        f"[{ratio_min:.2f}, {ratio_max:.2f}]. This prediction is an extrapolation — "
        "treat it with caution."
    )

X = build_features(demand, supply, temp_c, rain, is_weekend)
prediction = float(predict_surge(model, X)[0])
ratio = demand / supply

# ---------------------------------------------------------------------------
# Prediction panel
# ---------------------------------------------------------------------------
left, right = st.columns([1, 1.4])

with left:
    st.markdown("### Predicted surge multiplier")
    color = surge_color(prediction)
    st.markdown(
        f'<div class="surge-badge" style="background:{color}18; color:{color}; '
        f'border: 2px solid {color};">{prediction:.2f}×</div>',
        unsafe_allow_html=True,
    )
    if prediction < 1.05:
        st.success("Normal pricing — supply comfortably meets demand.")
    elif prediction < 1.2:
        st.warning("Moderate surge — demand is outpacing available drivers.")
    else:
        st.error("High surge — strong imbalance between demand and supply.")

with right:
    st.markdown("### Input summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Demand / supply", f"{ratio:.2f}")
    c2.metric("Weather", "Rain" if rain else "Clear")
    c3.metric("Day type", "Weekend" if is_weekend else "Weekday")

    st.markdown("### Feature vector sent to the model")
    st.dataframe(X, use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------------
st.markdown("## 📊 Model performance on held-out data")
scores_path = RESULTS_DIR / "model_scores.csv"
summary_path = RESULTS_DIR / "training_summary.json"

if scores_path.exists():
    scores = pd.read_csv(scores_path, index_col=0)
    cols = st.columns(4)
    svr_test = scores.loc["SVR | test"]
    for col, (label, key, fmt) in zip(
        cols,
        [("R²", "R2", "{:.4f}"), ("RMSE", "RMSE", "{:.4f}"),
         ("MAE", "MAE", "{:.4f}"), ("MSE", "MSE", "{:.6f}")],
        strict=False,
    ):
        col.markdown(
            f'<div class="metric-card"><div class="metric-value">{fmt.format(svr_test[key])}</div>'
            f'<div class="metric-label">{label} · test set</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.dataframe(scores.round(4), use_container_width=True)

    fig = go.Figure()
    labels = [idx.split(" |")[0] for idx in scores.index if idx.endswith("| test")]
    values = [scores.loc[idx, "R2"] for idx in scores.index if idx.endswith("| test")]
    fig.add_bar(x=labels, y=values, marker_color=["#94a3b8", "#f59e0b", "#2563eb"][: len(values)])
    fig.update_layout(
        title="R² comparison on the test set (higher is better)",
        yaxis_title="R²",
        yaxis_range=[min(0, min(values) - 0.05), 1.02],
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Run `python scripts/train.py` to generate the score table.")

st.divider()

# ---------------------------------------------------------------------------
# Data explorer
# ---------------------------------------------------------------------------
st.markdown("## 🔎 Explore the data")
df = df_for_ranges
tab1, tab2, tab3 = st.tabs(["Surge vs demand/supply", "Target distribution", "Raw sample"])

with tab1:
    sample = df.sample(min(6_000, len(df)), random_state=0)
    fig = go.Figure()
    for rain_value, label, color in [(0, "Clear", "#f59e0b"), (1, "Rain", "#2563eb")]:
        subset = sample[sample["rain"] == rain_value]
        fig.add_scatter(
            x=subset["demand_supply_ratio"],
            y=subset["surge_multiplier_noisy"],
            mode="markers",
            name=label,
            marker={"size": 5, "opacity": 0.35, "color": color},
        )
    fig.update_layout(
        xaxis_title="Demand / supply ratio",
        yaxis_title="Surge multiplier",
        height=480,
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = go.Figure(go.Histogram(x=df["surge_multiplier_noisy"], nbinsx=60, marker_color="#2563eb"))
    fig.update_layout(xaxis_title="Surge multiplier", yaxis_title="Rows", height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"{len(df):,} rows · {(df['surge_multiplier_noisy'] == 1.0).mean():.1%} of rows are exactly 1.0 "
        f"(no surge) · mean {df['surge_multiplier_noisy'].mean():.3f} · max {df['surge_multiplier_noisy'].max():.3f}"
    )

with tab3:
    st.dataframe(df.head(200), use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Built from the original Colab notebook · "
    "SVR(kernel='rbf', C=1, epsilon=0.02, gamma='scale') · StandardScaler"
)
