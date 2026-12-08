"""Cached, expensive-to-create resources: models and the webcam handle.

Using st.cache_resource means each of these is created exactly once per running Streamlit
process and shared by every page, instead of being reloaded on every script rerun.
"""
import cv2
import streamlit as st

from config import DEVICE, MODEL_PATHS
from core.depth_engine import DepthEngine
from core.face_engine import FaceEngine
from core.liveness import LivenessDetector


@st.cache_resource(show_spinner="Loading face recognition model (first run downloads pretrained weights)...")
def get_face_engine() -> FaceEngine:
    return FaceEngine(device=DEVICE)


@st.cache_resource(show_spinner="Loading MiDaS depth estimation model (first run downloads weights, needs internet)...")
def get_depth_engine() -> DepthEngine:
    return DepthEngine(device=DEVICE)


@st.cache_resource(show_spinner=False)
def get_liveness_detector(mode, revision=None) -> LivenessDetector:
    # Revision is included in the cache key so replacing a model reloads it.
    return LivenessDetector(str(MODEL_PATHS[mode]), mode)


@st.cache_resource(show_spinner="Opening webcam...")
def get_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap
