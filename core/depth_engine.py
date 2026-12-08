"""Monocular depth estimation using the pretrained MiDaS network.

MiDaS produces a relative (inverse) depth map from a single RGB frame -- there is no dedicated
depth-sensing camera in this configuration, so absolute metric distances are not available. What
the model predicts is an image-derived representation, not measured surface geometry.
A face displayed on paper or a screen may also receive face-like estimated depth.
Its usefulness for spoof detection must be established through held-out comparisons.
"""
import builtins

import cv2
import numpy as np
import torch


def _load_midas_hub_modules():
    """torch.hub.load("intel-isl/MiDaS", ...) internally makes a *nested* torch.hub.load
    call to fetch its EfficientNet-Lite backbone from a second repo, and that nested call
    does not inherit trust_repo=True. Left alone, it blocks on an interactive
    "do you trust this repository?" confirmation, which crashes any non-interactive process
    (including this app) with EOFError. Both repos (intel-isl/MiDaS, rwightman/gen-efficientnet-pytorch)
    are the official, well-known sources for these weights, so the confirmation is answered
    programmatically here instead of requiring a manual terminal prompt.
    """
    original_input = builtins.input
    builtins.input = lambda *args, **kwargs: "y"
    try:
        model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    finally:
        builtins.input = original_input
    return model, transforms


class DepthEngine:
    def __init__(self, device: str = "cpu"):
        self.device = device
        model, transforms = _load_midas_hub_modules()
        self.model = model.to(device).eval()
        self.transform = transforms.small_transform

    def estimate(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Return a per-frame min-max normalized relative depth map, same H x W as the input."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(rgb).to(self.device)
        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        depth = prediction.cpu().numpy()
        d_min, d_max = float(depth.min()), float(depth.max())
        depth = (depth - d_min) / (d_max - d_min + 1e-8)
        return depth.astype(np.float32)
