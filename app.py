from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "ifood_cleaned.csv"
MODEL_PATH = APP_DIR / "models" / "campaign_model.joblib"
AGE_GROUP_ORDER = ["18-35", "36-50", "51-65", "65+"]
CHILD_COUNT_ORDER = [0, 1, 2, 3]

st.set_page_config(
    page_title="Marketing Campaign ROI & Targeting Simulator",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: #f5f8fc;
        border: 1px solid #e4eaf2;
        border-radius: 12px;
        padding: 1rem 1.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading customer data...")
def load_customer_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


@st.cache_resource(show_spinner="Loading calibrated campaign model...")
def load_model_artifact(model_path: str) -> dict:
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or not {"model", "feature_columns"} <= artifact.keys():
        raise ValueError("The campaign model artifact must contain 'model' and 'feature_columns'.")
    return artifact


st.title("Marketing Campaign ROI & Targeting Simulator")
st.caption(
    "Set campaign economics, focus outreach on likely responders, and compare "
    "projected outcomes with historical conversions."
)

if not DATA_PATH.is_file():
    st.error(f"Customer data file not found: {DATA_PATH}")
    st.stop()
if not MODEL_PATH.is_file():
    st.error(f"Calibrated model file not found: {MODEL_PATH}")
    st.stop()

customers = load_customer_data(str(DATA_PATH))
model_artifact = load_model_artifact(str(MODEL_PATH))
campaign_model = model_artifact["model"]
feature_columns = model_artifact["feature_columns"]
missing_features = [column for column in feature_columns if column not in customers.columns]
if missing_features:
    st.error(f"Model features missing from customer data: {', '.join(missing_features)}")
    st.stop()

customers = customers.copy()
customers["Prob_Response"] = campaign_model.predict_proba(customers[feature_columns])[:, 1]

st.sidebar.header("Campaign Assumptions")
contact_cost = st.sidebar.slider(
    "Contact Cost per Customer (₹)",
    min_value=50,
    max_value=1000,
    value=250,
    step=50,
)
conversion_profit = st.sidebar.slider(
    "Profit per Conversion (₹)",
    min_value=500,
    max_value=10000,
    value=2000,
    step=500,
)
auto_optimize = st.sidebar.checkbox(
    "Auto-select Profit-Optimal Threshold",
    value=True,
)
manual_threshold = None
if not auto_optimize:
    manual_threshold = st.sidebar.slider(
        "Probability Threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.30,
        step=0.01,
    )

thresholds = np.arange(5, 91, dtype=float) / 100
profit_rows = []
for threshold in thresholds:
    target_mask = customers["Prob_Response"].to_numpy() >= threshold
    targeted_count = int(target_mask.sum())
    expected_conversions = float(customers.loc[target_mask, "Prob_Response"].sum())
    historical_conversions = int(customers.loc[target_mask, "Response"].sum())
    campaign_cost = targeted_count * contact_cost
    expected_net_profit = expected_conversions * conversion_profit - campaign_cost
    historical_net_profit = historical_conversions * conversion_profit - campaign_cost
    profit_rows.append(
        {
            "Threshold": threshold,
            "Customers Targeted": targeted_count,
            "Expected Conversions": expected_conversions,
            "Historical Conversions": historical_conversions,
            "Campaign Cost (₹)": campaign_cost,
            "Expected Net Profit (₹)": expected_net_profit,
            "Historical Net Profit (₹)": historical_net_profit,
        }
    )

profit_curve = pd.DataFrame(profit_rows)
optimal_row = profit_curve.loc[profit_curve["Expected Net Profit (₹)"].idxmax()]
optimal_threshold = float(optimal_row["Threshold"])
active_threshold = optimal_threshold if auto_optimize else manual_threshold

targeted_mask = customers["Prob_Response"] >= active_threshold
targeted_customers = customers.loc[targeted_mask].copy()
targeted_count = len(targeted_customers)
targeted_percent = targeted_count / len(customers) * 100
campaign_cost = targeted_count * contact_cost
expected_conversions = float(targeted_customers["Prob_Response"].sum())
expected_net_profit = expected_conversions * conversion_profit - campaign_cost
roi_percent = expected_net_profit / campaign_cost * 100 if campaign_cost else 0.0

st.sidebar.divider()
if auto_optimize:
    st.sidebar.success(f"Profit-optimal threshold: {optimal_threshold:.2f}")
else:
    st.sidebar.caption(f"Using manual threshold: {active_threshold:.2f}")

metric_columns = st.columns(4)
metric_columns[0].metric(
    "Customers Targeted",
    f"{targeted_count:,}",
    f"{targeted_percent:.1f}% of customers",
)
metric_columns[1].metric("Campaign Cost", f"₹{campaign_cost:,.0f}")
metric_columns[2].metric("Expected Net Profit", f"₹{expected_net_profit:,.0f}")
metric_columns[3].metric("ROI", f"{roi_percent:.1f}%")

chart_left, chart_right = st.columns(2)
with chart_left:
    st.subheader("Profit Curve")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        profit_curve["Threshold"],
        profit_curve["Expected Net Profit (₹)"],
        label="Projected (expected conversions)",
        color="#1769aa",
        linewidth=2.5,
    )
    ax.plot(
        profit_curve["Threshold"],
        profit_curve["Historical Net Profit (₹)"],
        label="Backtested (historical conversions)",
        color="#e08b36",
        linewidth=2,
    )
    ax.axvline(
        active_threshold,
        color="#bd3d3a",
        linestyle="--",
        linewidth=1.8,
        label=f"Active threshold: {active_threshold:.2f}",
    )
    ax.set_xlabel("Probability Threshold")
    ax.set_ylabel("Net Profit (₹)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"₹{value:,.0f}"))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with chart_right:
    st.subheader("Target Customer Breakdown")
    breakdown_by = st.radio(
        "Group targeted customers by",
        ["Age_Group", "Total_Children"],
        horizontal=True,
        format_func=lambda value: "Age Group" if value == "Age_Group" else "Children in Household",
    )
    if breakdown_by == "Age_Group":
        group_counts = (
            targeted_customers["Age_Group"]
            .value_counts()
            .reindex(AGE_GROUP_ORDER, fill_value=0)
        )
        category_axis_label = "Age Group"
    else:
        group_counts = (
            targeted_customers["Total_Children"]
            .value_counts()
            .reindex(CHILD_COUNT_ORDER, fill_value=0)
            .sort_index()
        )
        category_axis_label = "Children in Household"

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(
        group_counts.index.astype(str),
        group_counts.values,
        color="#4c91c4",
        width=0.65,
    )
    ax.bar_label(bars, padding=3, fmt="%d")
    ax.set_xlabel(category_axis_label)
    ax.set_ylabel("Customers Targeted")
    ax.set_title(f"Targeted Customers by {category_axis_label}")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Top 20 Highest-Propensity Customers")
preview_columns = [
    "Age",
    "Age_Group",
    "Income",
    "Total_Spend",
    "Total_Purchases",
    "Total_Children",
    "Prob_Response",
    "Response",
]
top_customers = targeted_customers.nlargest(20, "Prob_Response")
st.dataframe(
    top_customers[preview_columns].style.format(
        {
            "Income": "₹{:,.0f}",
            "Total_Spend": "₹{:,.0f}",
            "Prob_Response": "{:.1%}",
        }
    ),
    width="stretch",
    hide_index=True,
)

st.download_button(
    "Download targeted customers (CSV)",
    data=targeted_customers.to_csv(index=False).encode("utf-8"),
    file_name="targeted_customers.csv",
    mime="text/csv",
)