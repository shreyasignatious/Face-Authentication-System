"""Explicit verification attempts with a trained model and consecutive-frame evidence."""
import json
import time
import uuid
import cv2
import streamlit as st

from config import (ATTACK_TYPES, AUTH_REQUIRED_FRAMES, COMPARISON_REPORT_PATH,
                    DEPTH_PATCH_SIZE, MODEL_MODES, MODEL_PATHS)
from core.database import get_all_users, init_db, log_attempt, update_ground_truth
from core.loaders import get_camera, get_depth_engine, get_face_engine, get_liveness_detector
from core.state import init_session_state
from core.verification import VerificationGate

st.set_page_config(page_title="Authenticate", layout="wide")
init_db()
init_session_state()
st.title("Webcam Authentication")
st.caption("Each attempt requires the same recognized identity and passing liveness across at least five frames and one second. This experimental check does not prove physical presence.")
mode = st.selectbox("Liveness model", MODEL_MODES, index=2)
path = MODEL_PATHS[mode]
revision = path.stat().st_mtime_ns if path.exists() else None
detector = get_liveness_detector(mode, revision)
try:
    report = json.loads(COMPARISON_REPORT_PATH.read_text(encoding="utf-8"))
    ready = detector.model is not None and report["run_id"] == detector.run_id
except (OSError, ValueError, KeyError):
    ready = False

signature = (mode, revision, st.session_state.recognition_threshold)
if st.session_state.get("auth_signature") != signature:
    st.session_state.auth_signature = signature
    st.session_state.auth_active = False
    st.session_state.auth_gate = VerificationGate()
    st.session_state.auth_result = None
if not ready:
    st.warning("Authentication unavailable. Collect paired data and complete three-model training first. Missing, incompatible or partially updated models cannot grant access.")
    st.session_state.auth_active = False
    st.session_state.auth_gate.reset()
    st.session_state.auth_result = None
else:
    st.caption(f"Validation-calibrated threshold: {detector.threshold:.6f}. Model run: {detector.run_id[:8]}")
if st.button("Start a new verification", disabled=not ready):
    st.session_state.auth_active = True
    st.session_state.auth_gate = VerificationGate()
    st.session_state.auth_started = time.monotonic()
    st.session_state.auth_attempt_id = uuid.uuid4().hex
    st.session_state.auth_timings = []
    st.session_state.auth_result = None
if st.button("Cancel verification", disabled=not st.session_state.get("auth_active", False)):
    st.session_state.auth_active = False
    st.session_state.auth_gate.reset()
    st.session_state.auth_result = {"decision": "UNVERIFIED", "message": "Verification cancelled."}


def finish(decision, message, name=None, similarity=0.0, liveness="unverified", score=None):
    timings = st.session_state.auth_timings
    latency = sum(timings) / len(timings) if timings else None
    log_id = log_attempt(name, similarity, liveness, score, latency, decision,
                         mode, detector.run_id, st.session_state.auth_attempt_id)
    st.session_state.last_log_id = log_id
    st.session_state.auth_active = False
    st.session_state.auth_gate.reset()
    st.session_state.auth_result = {"decision": decision, "message": message}
    st.rerun()


@st.fragment(run_every=0.1)
def verify():
    if not st.session_state.get("auth_active", False):
        return
    gate = st.session_state.auth_gate
    if time.monotonic() - st.session_state.auth_started > 20:
        finish("UNVERIFIED", "Verification timed out. Start a new attempt.")
    started = time.perf_counter()
    try:
        ok, frame = get_camera().read()
        if not ok:
            finish("UNVERIFIED", "Camera read failed.")
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_engine = get_face_engine()
        box, _, pil_img = face_engine.detect_primary_face(rgb, require_single=True)
        if box is None:
            gate.reset()
            st.image(rgb, width="stretch")
            st.info("Show exactly one clear face. Previous evidence has been reset.")
            return
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            gate.reset()
            st.warning("Invalid face region. Please reposition.")
            return
        size = (DEPTH_PATCH_SIZE, DEPTH_PATCH_SIZE)
        rgb_patch = cv2.resize(rgb[y1:y2, x1:x2], size)
        depth_patch = None
        if mode != "rgb":
            depth_map = get_depth_engine().estimate(frame)
            depth_patch = cv2.resize(depth_map[y1:y2, x1:x2], size)
        live, score, _ = detector.predict(rgb_patch, depth_patch)
        name, similarity = None, 0.0
        if live:
            embedding = face_engine.get_embedding(pil_img, box)
            if embedding is not None:
                name, similarity = face_engine.match(embedding, get_all_users(),
                                                     st.session_state.recognition_threshold)
        elapsed = (time.perf_counter() - started) * 1000
        st.session_state.auth_timings.append(elapsed)
        granted = gate.update(name, live, time.monotonic())
        cv2.rectangle(rgb, (x1, y1), (x2, y2), (0, 200, 0) if live else (255, 0, 0), 2)
        st.image(rgb, width="stretch")
        st.caption(f"Liveness score: {score:.3f}; similarity: {similarity:.3f}; frame processing: {elapsed:.0f} ms")
        if time.monotonic() - st.session_state.auth_started > 20:
            finish("UNVERIFIED", "Verification timed out. Models may need to warm up; retry.")
        if not live:
            finish("DENIED", "Liveness check failed.", liveness="spoof", score=score)
        if not name:
            finish("DENIED", "Identity could not be verified.", similarity=similarity, liveness="real", score=score)
        if granted:
            finish("GRANTED", f"Access granted: {name}", name, similarity, "real", score)
        st.info(f"Verifying {name}: {gate.count}/{AUTH_REQUIRED_FRAMES} consecutive frames (minimum one second).")
    except Exception as exc:
        finish("UNVERIFIED", f"Verification could not complete: {exc}")


if st.session_state.get("auth_active", False):
    verify()
result = st.session_state.get("auth_result")
if result:
    {"GRANTED": st.success, "DENIED": st.error, "UNVERIFIED": st.warning}[result["decision"]](result["message"])
if st.session_state.last_log_id is not None and not st.session_state.get("auth_active", False):
    st.subheader(f"Label completed attempt #{st.session_state.last_log_id}")
    attack = st.selectbox("Actual presentation type", ATTACK_TYPES, index=None,
                         placeholder="Select the true presentation type")
    identity = st.radio("Was the identity decision correct?", ["N/A", "Yes", "No"], horizontal=True)
    if st.button("Save ground truth", disabled=attack is None):
        update_ground_truth(st.session_state.last_log_id, gt_identity_correct=identity, attack_type=attack)
        st.success("Ground truth saved for this completed attempt.")
