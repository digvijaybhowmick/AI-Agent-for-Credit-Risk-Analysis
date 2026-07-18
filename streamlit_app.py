from pathlib import Path

import pandas as pd
import streamlit as st

from main import run


st.set_page_config(
    page_title="Autonomous Model Development Agent",
    page_icon="🧠",
    layout="wide",
)
st.title("🧠 Autonomous Model Development Agent")
st.write(
    "Upload a binary-classification CSV, select the target, and the agents "
    "will profile, reason, engineer features, compare standalone and "
    "ensemble models, validate, explain, monitor, and report."
)

uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
if uploaded is not None:
    data = pd.read_csv(uploaded)
    st.success(f"Loaded {len(data):,} rows and {data.shape[1]} columns.")
    target = st.selectbox(
        "Select target variable",
        options=list(data.columns),
        index=len(data.columns) - 1,
    )
    st.dataframe(data.head(20), use_container_width=True)

    if st.button("Run autonomous pipeline", type="primary"):
        if data[target].nunique(dropna=False) != 2:
            st.error("The selected target must contain exactly two classes.")
        else:
            with st.spinner(
                "Agents are profiling, training, validating, and reporting…"
            ):
                try:
                    result = run(
                        dataframe=data,
                        target_column=target,
                        filename=uploaded.name,
                    )
                except Exception as exc:
                    st.exception(exc)
                else:
                    metrics = result["governance"]["metrics"]
                    first, second, third, fourth = st.columns(4)
                    first.metric("Winner", result["winner"])
                    second.metric("ROC AUC", f"{metrics['roc_auc']:.4f}")
                    third.metric("F1", f"{metrics['f1']:.4f}")
                    fourth.metric(
                        "Governance",
                        result["governance"]["status"],
                    )
                    st.subheader("Validation metrics")
                    st.json(metrics)
                    st.subheader("Strategy reasoning")
                    for reason in result["strategy"]["reasoning"]:
                        st.write(f"• {reason}")

                    report_path = Path(result["report"]["path"])
                    metadata_path = Path(result["metadata_path"])
                    st.download_button(
                        "Download HTML model report",
                        report_path.read_bytes(),
                        file_name=report_path.name,
                        mime="text/html",
                    )
                    st.download_button(
                        "Download model metadata",
                        metadata_path.read_bytes(),
                        file_name=metadata_path.name,
                        mime="application/json",
                    )
