"""Shared Streamlit session-state defaults, initialized once per session and reused across pages."""
import streamlit as st

from config import DEFAULT_RECOGNITION_THRESHOLD


def init_session_state():
    defaults = {
        "recognition_threshold": DEFAULT_RECOGNITION_THRESHOLD,
        "camera_on_enroll": False,
        "camera_on_auth": False,
        "camera_on_collect": False,
        "enroll_samples": [],
        "last_log_id": None,
        "last_log_ts": 0.0,
        "last_decision": None,
        "collect_label": "real",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
