"""Central configuration: paths, device selection, and tunable defaults."""
import os
from pathlib import Path

import torch

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "face_auth.db"

LIVENESS_DATA_DIR = DATA_DIR / "liveness_dataset"
LIVENESS_REAL_DIR = LIVENESS_DATA_DIR / "real"
LIVENESS_SPOOF_DIR = LIVENESS_DATA_DIR / "spoof"

MODEL_DIR = DATA_DIR / "models"

for _dir in (DATA_DIR, LIVENESS_DATA_DIR, LIVENESS_REAL_DIR, LIVENESS_SPOOF_DIR, MODEL_DIR):
    os.makedirs(_dir, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_RECOGNITION_THRESHOLD = 0.65

DEPTH_PATCH_SIZE = 64
MIN_ENROLL_SAMPLES = 3
MIN_TRAIN_SAMPLES_PER_CLASS = 10

# Depth is estimated from the same RGB webcam; no depth hardware is required.
MODEL_MODES = ("rgb", "depth", "rgb_depth")
MODEL_PATHS = {mode: MODEL_DIR / f"liveness_{mode}_v2.pt" for mode in MODEL_MODES}
PAIRED_DATA_DIR = LIVENESS_DATA_DIR / "paired"
PAIRED_DATA_DIR.mkdir(parents=True, exist_ok=True)
COMPARISON_REPORT_PATH = MODEL_DIR / "comparison_v2.json"
ATTACK_TYPES = ("live", "printed_photo", "screen_photo", "video_replay")
DATA_SPLITS = ("train", "validation", "test")
AUTH_REQUIRED_FRAMES = 5
AUTH_MIN_SECONDS = 1.0
AUTH_MAX_GAP_SECONDS = 3.0
