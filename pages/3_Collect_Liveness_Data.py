"""Capture paired RGB and estimated-depth samples from the same frame."""
import uuid
import cv2
import pandas as pd
import streamlit as st

from config import ATTACK_TYPES, DATA_SPLITS, DEPTH_PATCH_SIZE, PAIRED_DATA_DIR
from core.dataset import load_dataset, save_sample
from core.loaders import get_camera, get_depth_engine, get_face_engine
from core.state import init_session_state

st.set_page_config(page_title="Collect Liveness Data", layout="wide")
init_session_state()
st.title("Collect Paired RGB / Estimated-Depth Data")
st.markdown("""Use the same subject ID for a person and all photos/videos depicting that person.
Each person belongs to one split only. Use different people for training, validation and testing.
Capture all four presentation types in every split, over independent sessions, lighting and display devices.
A new session means a new recording occasion, not just the next frame.""")
st.caption("Older depth-only .npy files are preserved but cannot be used for this paired comparison.")
subject = st.text_input("Subject ID (person depicted)", key="capture_subject")
split = st.selectbox("Dataset split", DATA_SPLITS)
attack = st.selectbox("Presentation type", ATTACK_TYPES)
if "capture_session" not in st.session_state:
    st.session_state.capture_session = uuid.uuid4().hex
if st.button("Start a new capture session"):
    st.session_state.capture_session = uuid.uuid4().hex
st.caption(f"Capture session: {st.session_state.capture_session}")
try:
    records, _ = load_dataset(PAIRED_DATA_DIR)
    if records:
        st.dataframe(pd.crosstab(pd.Series([r["split"] for r in records], name="Split"),
                                pd.Series([r["attack"] for r in records], name="Type")), width="stretch")
except (ValueError, OSError, KeyError) as exc:
    st.error(f"Dataset needs attention: {exc}")
run_camera = st.checkbox("Start camera", key="camera_on_collect")


@st.fragment(run_every=0.15)
def capture_view():
    if not st.session_state.camera_on_collect:
        return
    try:
        ok, frame = get_camera().read()
        if not ok:
            st.warning("Could not read from webcam.")
            return
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box, prob, _ = get_face_engine().detect_primary_face(rgb, require_single=True)
        display = rgb.copy()
        valid = False
        if box is not None:
            h, w = rgb.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            valid = x2 > x1 and y2 > y1
            if valid:
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 200, 0), 2)
        st.image(display, width="stretch")
        if not valid:
            st.info("Show one face clearly to the camera.")
        if st.button("Capture this sample", disabled=not valid or not subject.strip()):
            depth = get_depth_engine().estimate(frame)
            size = (DEPTH_PATCH_SIZE, DEPTH_PATCH_SIZE)
            rgb_patch = cv2.resize(rgb[y1:y2, x1:x2], size)
            depth_patch = cv2.resize(depth[y1:y2, x1:x2], size)
            save_sample(PAIRED_DATA_DIR, rgb_patch, depth_patch, subject,
                        st.session_state.capture_session, split, attack)
            st.rerun()
    except Exception as exc:
        st.error(f"Capture failed: {exc}")


if run_camera:
    capture_view()
