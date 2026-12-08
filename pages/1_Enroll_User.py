"""Enroll a new user by capturing several live face samples and averaging their embeddings."""
import cv2
import numpy as np
import streamlit as st

from config import MIN_ENROLL_SAMPLES
from core.database import add_user, delete_user, list_users, user_exists, init_db
from core.loaders import get_camera, get_face_engine
from core.state import init_session_state

st.set_page_config(page_title="Enroll User", page_icon="🧑", layout="wide")
init_session_state()
init_db()
st.title("🧑 Enroll a New User")

st.markdown(
    f"Capture at least **{MIN_ENROLL_SAMPLES}** clear face samples from slightly different "
    "angles, then save the enrollment. The system averages their deep-learning face embeddings "
    "into one reference identity stored in the database."
)

name = st.text_input("User name / ID", key="enroll_name").strip()

col_a, col_b = st.columns([2, 1])

with col_a:
    run_camera = st.checkbox("Start camera", key="camera_on_enroll")
    frame_slot = st.empty()
    status_slot = st.empty()

with col_b:
    st.markdown("**Captured samples**")
    sample_slot = st.empty()
    capture_btn = st.button("📸 Capture Sample", disabled=not run_camera or not name)
    reset_btn = st.button("🔄 Reset samples")
    save_btn = st.button(
        "💾 Save Enrollment",
        type="primary",
        disabled=len(st.session_state.enroll_samples) < MIN_ENROLL_SAMPLES or not name,
    )

if reset_btn:
    st.session_state.enroll_samples = []
    st.rerun()


@st.fragment(run_every=0.08)
def live_preview():
    if not st.session_state.camera_on_enroll:
        frame_slot.info("Camera is off.")
        return
    cam = get_camera()
    ok, frame = cam.read()
    if not ok:
        status_slot.error("Could not read from webcam. Is it connected and not in use by another app?")
        return
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    engine = get_face_engine()
    box, prob, _ = engine.detect_primary_face(rgb)
    display = frame.copy()
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 200, 0), 2)
        status_slot.success(f"Face detected (confidence {prob:.2f}).")
    else:
        status_slot.warning("No face detected.")
    frame_slot.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")


if run_camera:
    live_preview()
else:
    frame_slot.info("Turn on the camera to begin.")

if capture_btn and run_camera and name:
    cam = get_camera()
    ok, frame = cam.read()
    if not ok:
        st.error("Could not read from webcam.")
    else:
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        engine = get_face_engine()
        box, prob, pil_img = engine.detect_primary_face(rgb)
        if box is None:
            st.warning("No face detected in this frame - try again.")
        else:
            embedding = engine.get_embedding(pil_img, box)
            if embedding is None:
                st.warning("Could not extract a face embedding - try again.")
            else:
                x1, y1, x2, y2 = [int(v) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                crop = rgb[y1:int(y2), x1:int(x2)]
                st.session_state.enroll_samples.append({"embedding": embedding, "thumb": crop})
                st.rerun()

samples = st.session_state.enroll_samples
with sample_slot.container():
    st.write(f"{len(samples)} sample(s) captured")
    if samples:
        thumb_cols = st.columns(min(len(samples), 5))
        for i, s in enumerate(samples[-5:]):
            thumb_cols[i % 5].image(s["thumb"], width=80)

if save_btn:
    if user_exists(name):
        st.error(f"A user named '{name}' is already enrolled. Delete them first or choose a different name.")
    else:
        embs = np.stack([s["embedding"] for s in samples])
        avg = embs.mean(axis=0)
        avg = avg / (np.linalg.norm(avg) + 1e-8)
        add_user(name, avg.astype(np.float32))
        st.session_state.enroll_samples = []
        st.success(f"User '{name}' enrolled successfully.")

st.divider()
st.subheader("Enrolled users")
users_df = list_users()
if users_df.empty:
    st.caption("No users enrolled yet.")
else:
    st.dataframe(users_df, width="stretch", hide_index=True)
    to_delete = st.selectbox("Select a user to delete", ["-"] + users_df["name"].tolist())
    if st.button("🗑️ Delete selected user", disabled=to_delete == "-"):
        delete_user(to_delete)
        st.rerun()
