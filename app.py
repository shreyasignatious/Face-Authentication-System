"""Home page for the RGB and estimated-depth spoof-detection experiment."""
import streamlit as st
from config import DEVICE, MODEL_PATHS
from core.database import count_users, init_db
from core.state import init_session_state

st.set_page_config(page_title="Webcam Face Authentication", layout="wide")
init_db()
init_session_state()
st.title("Webcam Face Authentication")
st.caption("Compare RGB images, estimated depth, and their combination for face spoof detection.")
st.info("Uses an ordinary RGB webcam. MiDaS estimates relative depth from images; it does not measure physical depth. This is an experimental system.")
with st.sidebar:
    st.header("Identity matching")
    st.session_state.recognition_threshold = st.slider(
        "Face match threshold (cosine similarity)", 0.30, 0.95,
        value=float(st.session_state.recognition_threshold), step=0.01,
        help="Higher values make identity matching stricter. Liveness thresholds are calibrated during training.")
a, b, c = st.columns(3)
a.metric("Compute device for face/depth", DEVICE.upper())
b.metric("Enrolled users", count_users())
c.metric("Comparison model files", f"{sum(p.exists() for p in MODEL_PATHS.values())}/3")
st.markdown("""
1. **Enroll User:** register the identities allowed to authenticate.
2. **Collect Liveness Data:** capture paired RGB/depth samples for live faces, printed photos, screen photos, and video replays. Use different people for training, validation, and testing.
3. **Train Spoof Model:** train all three modes on identical splits and calibrate each threshold using validation data.
4. **Authenticate:** select a trained mode. Access requires consistent identity and liveness across multiple frames.
5. **Evaluate:** compare modes on the same held-out samples, including accepted attacks, rejected genuine faces, and classifier latency.

The experiment asks whether estimated depth improves on RGB-only detection. No improvement is assumed in advance. Missing or incompatible models cannot grant access.
""")
