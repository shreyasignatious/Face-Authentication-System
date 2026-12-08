"""Experimental RGB / estimated-depth classifiers; missing models never authenticate."""
import numpy as np
import torch
from torch import nn
from config import DEPTH_PATCH_SIZE, MODEL_MODES


def model_input(rgb, depth, mode):
    if mode not in MODEL_MODES:
        raise ValueError("Unknown liveness mode")
    parts = []
    if mode != "depth":
        rgb = np.asarray(rgb)
        if rgb.shape != (DEPTH_PATCH_SIZE, DEPTH_PATCH_SIZE, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected a uint8 RGB face crop")
        parts.append(rgb.astype(np.float32).transpose(2, 0, 1) / 255.0)
    if mode != "rgb":
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape != (DEPTH_PATCH_SIZE, DEPTH_PATCH_SIZE):
            raise ValueError("Invalid depth patch shape")
        if not np.isfinite(depth).all() or depth.min() < 0 or depth.max() > 1:
            raise ValueError("Depth must be finite and normalized to [0, 1]")
        parts.append(depth[None])
    return (np.concatenate(parts, axis=0) - 0.5) / 0.5


class LivenessCNN(nn.Module):
    def __init__(self, mode="depth"):
        super().__init__()
        channels = {"rgb": 3, "depth": 1, "rgb_depth": 4}[mode]
        self.features = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


class LivenessDetector:
    def __init__(self, model_path, mode):
        self.mode, self.model, self.error = mode, None, None
        self.threshold, self.run_id = None, None
        try:
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            if checkpoint.get("version") != 2 or checkpoint.get("mode") != mode:
                raise ValueError("Incompatible model; train the comparison models")
            self.threshold = float(checkpoint["threshold"])
            if not 0 < self.threshold <= 1.000001:
                raise ValueError("Invalid calibrated threshold")
            self.run_id = checkpoint["run_id"]
            model = LivenessCNN(mode)
            model.load_state_dict(checkpoint["state_dict"])
            self.model = model.eval()
        except Exception as exc:
            # A corrupt or old checkpoint must not enable the heuristic fallback.
            self.error = f"Model unavailable: {exc}"

    def predict(self, rgb, depth=None):
        if self.model is None:
            return False, None, self.mode
        x = torch.from_numpy(model_input(rgb, depth, self.mode)).unsqueeze(0)
        with torch.inference_mode():
            score = float(torch.softmax(self.model(x), dim=1)[0, 1])
        return bool(np.isfinite(score) and score >= self.threshold), score, self.mode
