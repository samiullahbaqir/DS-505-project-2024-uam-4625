"""Streamlit dashboard for utility bill fraud detection."""
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.generator import make_data
from src.predict import predict_frame, predict_transaction

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "synthetic_transactions.csv"
SAMPLE_PATH = BASE_DIR / "data" / "sample_transactions.csv"
COLUMNS = ["account_id", "timestamp", "utility_type", "region", "channel",
           "bill_amount", "paid_amount", "new_device", "consumer_no",
           "account_age_days"]
NORMAL = {"bill": 5000, "paid": 5000, "age": 365, "hour": 12,
          "consumers": 1, "new_device": False}
EXAMPLES = {
    "Normal payment": {},
    "Amount mismatch": {"paid": 4500},
    "Just below limit": {"bill": 49500, "paid": 49500},
    "Many consumers": {"consumers": 6},
    "New device": {"bill": 41000, "paid": 41000, "new_device": True},
    "New account": {"bill": 31000, "paid": 31000, "age": 40},
    "Night payment": {"bill": 36000, "paid": 36000, "hour": 2},
}
STYLE = {"Approve": ("#15803d", "#dcfce7"), "Review": ("#b45309", "#fef3c7"),
         "Block": ("#b91c1c", "#fee2e2")}

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 3rem;}
.banner {background: linear-gradient(90deg, #0f2a5f, #1d4ed8); color: white;
         padding: 22px 28px; border-radius: 14px; margin-bottom: 18px;}
.banner h2 {color: white; margin: 0; padding: 0;}
.banner p {margin: 6px 0 0; opacity: .85;}
.result {border-radius: 14px; padding: 18px 24px; margin: 8px 0 14px;}
.result b {font-size: 2rem;}
</style>
<div class="banner"><h2>Fraud and Suspicious Transaction Detection</h2>
<p>Utility Bill Payment Portal | Sami Ullah | 2024-UAM-4625</p></div>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Read the dataset, or generate it again if the file is missing."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    return make_data()


if not (BASE_DIR / "model.pkl").exists():
    st.error("model.pkl was not found. Put it in the same folder as app.py.")
    st.stop()

single_tab, csv_tab, chart_tab = st.tabs(
    ["🔍 Check a Payment", "📂 Upload CSV", "📊 Summary Charts"])

with single_tab:
    example = st.selectbox("Start with an example (you can change any value)", list(EXAMPLES))
    values = {**NORMAL, **EXAMPLES[example]}
    # The example name is part of each key, so the form refreshes with new values
    with st.form("payment"):
        first, second, third = st.columns(3)
        first.subheader("Account")
        account_id = first.number_input("Account ID", min_value=1, value=25)
        age = first.number_input("Account age (days)", min_value=0,
                                 value=values["age"], key=f"age{example}")
        region = first.selectbox("Region", ["Multan", "Lahore", "Karachi"])
        new_device = first.checkbox("New device", value=values["new_device"],
                                    key=f"device{example}")
        second.subheader("Bill")
        utility = second.selectbox("Utility type", ["electricity", "gas", "water", "internet"])
        consumer_no = second.number_input("Consumer number", min_value=1, value=12345)
        bill = second.number_input("Bill amount (Rs.)", min_value=1,
                                   value=values["bill"], key=f"bill{example}")
        paid = second.number_input("Paid amount (Rs.)", min_value=1,
                                   value=values["paid"], key=f"paid{example}")
        third.subheader("Payment")
        channel = third.selectbox("Channel", ["app", "web", "agent"])
        day = third.date_input("Date", value=date.today())
        clock = third.time_input("Time", value=time(values["hour"], 0), key=f"time{example}")
        consumers = third.number_input("Different consumers paid today", min_value=1,
                                       value=values["consumers"], key=f"many{example}")
        submitted = st.form_submit_button("Analyze payment", type="primary",
                                          use_container_width=True)

    if submitted:
        result = predict_transaction({
            "account_id": account_id, "consumer_no": consumer_no,
            "timestamp": datetime.combine(day, clock),
            "utility_type": utility, "region": region, "channel": channel,
            "bill_amount": bill, "paid_amount": paid,
            "account_age_days": age, "new_device": new_device,
            "bills_today": consumers, "unique_consumers_today": consumers,
        })
        colour, background = STYLE[result["decision"]]
        st.markdown(f'<div class="result" style="background:{background};color:{colour}">'
                    f'Decision<br><b>{result["decision"]}</b></div>', unsafe_allow_html=True)
        score = result["fraud_probability"]
        st.progress(min(score / 100, 1.0), text=f"Model fraud score: {score:.2f}%")
        st.write("**Reasons**")
        for reason in result["reasons"] or ["No strong suspicious signal"]:
            st.write("-", reason)

with csv_tab:
    st.write("Required columns: " + ", ".join(COLUMNS))
    if SAMPLE_PATH.exists():
        st.download_button("Download a sample CSV", SAMPLE_PATH.read_bytes(),
                           "sample_transactions.csv", "text/csv")
    uploaded = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
            missing = [c for c in COLUMNS if c not in frame.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            elif frame.empty or frame[COLUMNS].isna().any().any():
                st.error("The file is empty or has missing values.")
            else:
                output = predict_frame(frame)
                counts = output["decision"].value_counts()
                for box, name in zip(st.columns(3), STYLE):
                    box.metric(name, int(counts.get(name, 0)))
                st.dataframe(output, hide_index=True)
                st.download_button("Download results", output.to_csv(index=False),
                                   "predictions.csv", "text/csv")
        except (ValueError, TypeError) as error:
            st.error(f"The file could not be read: {error}")

with chart_tab:
    data = load_data()
    fraud = data[data["is_fraud"] == 1]
    first, second, third = st.columns(3)
    first.metric("Transactions", f"{len(data):,}")
    second.metric("Fraud cases", f"{len(fraud):,}")
    third.metric("Fraud rate", f"{data['is_fraud'].mean():.2%}")
    left, right = st.columns(2)
    left.subheader("Fraud by hour")
    left.bar_chart(fraud["timestamp"].dt.hour.value_counts().sort_index(),
                   x_label="Hour", y_label="Fraud cases")
    right.subheader("Fraud by utility type")
    right.bar_chart(fraud["utility_type"].value_counts(),
                    x_label="Utility type", y_label="Fraud cases")
