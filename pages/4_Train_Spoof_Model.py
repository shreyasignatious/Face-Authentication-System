"""Train and compare all three modes using fixed, separated datasets."""
import pandas as pd
import streamlit as st
from config import PAIRED_DATA_DIR, MODEL_PATHS, COMPARISON_REPORT_PATH, MIN_TRAIN_SAMPLES_PER_CLASS
from core.dataset import load_dataset, validate_training_data
from core.loaders import get_liveness_detector
from core.state import init_session_state
from core.trainer import train_comparison

st.set_page_config(page_title="Train Spoof Models", layout="wide")
init_session_state()
st.title("Train RGB and Estimated-Depth Models")
st.caption("All modes use identical subject-disjoint splits. Thresholds are selected on validation data; test data is scored afterward.")
st.info("These small CNNs are experimental. Minimum sample counts allow the workflow to run; they do not establish reliable spoof protection. Collect varied people, devices, lighting and independent sessions.")
try:
    records, _ = load_dataset(PAIRED_DATA_DIR)
    if records:
        st.dataframe(pd.crosstab(pd.Series([r["split"] for r in records], name="Split"),
                                pd.Series([r["attack"] for r in records], name="Type")), width="stretch")
    validate_training_data(records, MIN_TRAIN_SAMPLES_PER_CLASS)
    ready = True
except (ValueError, OSError, KeyError) as exc:
    st.warning(str(exc))
    ready = False
epochs = st.slider("Epochs per model", 1, 100, 25)
batch_size = st.selectbox("Batch size", [8, 16, 32], index=1)
st.caption("Re-training replaces the three comparison models and report. Enrollment data and samples are preserved. Do not tune settings using test results; use a fresh test set after exploratory comparisons.")
if st.button("Train all three models and evaluate", disabled=not ready, type="primary"):
    bar, status = st.progress(0.0), st.empty()
    def progress(mode, index, epoch, total, row):
        bar.progress((index + epoch / total) / 3)
        status.write(f"{mode}: epoch {epoch}/{total}; validation loss {row['validation_loss']:.4f}")
    try:
        with st.spinner("Training and evaluating..."):
            report = train_comparison(PAIRED_DATA_DIR, MODEL_PATHS, COMPARISON_REPORT_PATH,
                                      epochs, batch_size, progress)
        get_liveness_detector.clear()
        st.success("All three models saved. Open Evaluate for the held-out comparison.")
        st.dataframe(pd.DataFrame([
            {"mode": mode, "threshold": result["threshold"], **result["test"]}
            for mode, result in report["models"].items()]), width="stretch")
    except Exception as exc:
        get_liveness_detector.clear()
        st.error(f"Training did not complete: {exc}")
