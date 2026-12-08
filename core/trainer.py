"""Train all modes on identical subject-disjoint splits; calibrate on validation only."""
import copy
import json
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import MODEL_MODES, MIN_TRAIN_SAMPLES_PER_CLASS
from core.dataset import load_dataset, validate_training_data
from core.liveness import LivenessCNN, model_input


def error_rates(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    live = labels == 1
    accepted = scores >= threshold
    apcer = float(accepted[~live].mean()) if (~live).any() else None
    bpcer = float((~accepted[live]).mean()) if live.any() else None
    tp = int((~live & ~accepted).sum())
    fp = int((live & ~accepted).sum())
    fn = int((~live & accepted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"attack_acceptance_rate": apcer, "genuine_rejection_rate": bpcer,
            "accuracy": float((accepted == live).mean()),
            "spoof_precision": precision, "spoof_recall": recall,
            "spoof_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "balanced_error_rate": (apcer + bpcer) / 2 if apcer is not None and bpcer is not None else None}


def calibrate_threshold(labels, scores):
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or set(np.asarray(labels).tolist()) != {0, 1}:
        raise ValueError("Calibration requires finite scores and both classes")
    # Include reject-all; ties favor fewer accepted attacks.
    candidates = np.unique(np.r_[1e-6, scores[scores > 0], 1.000001])
    return float(min(candidates, key=lambda t: (
        error_rates(labels, scores, t)["balanced_error_rate"],
        error_rates(labels, scores, t)["attack_acceptance_rate"], -t)))


def score_model(model, inputs):
    with torch.inference_mode():
        return torch.cat([torch.softmax(model(x), dim=1)[:, 1]
                          for x in inputs.split(64)]).numpy()


def train_comparison(data_dir, model_paths, report_path, epochs=25, batch_size=16, progress_cb=None):
    if epochs < 1 or batch_size < 1 or set(model_paths) != set(MODEL_MODES):
        raise ValueError("Invalid training configuration")
    records, fingerprint = load_dataset(data_dir)
    validate_training_data(records, MIN_TRAIN_SAMPLES_PER_CLASS)
    split_rows = {s: [r for r in records if r["split"] == s] for s in ("train", "validation", "test")}
    run_id = uuid.uuid4().hex
    report = {"version": 2, "run_id": run_id, "dataset_sha256": fingerprint,
              "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "threshold_method": "Minimum validation balanced error; ties favor lower attack acceptance",
              "latency_scope": "CPU classifier plus crop tensor preparation only; excludes camera, face detection and MiDaS",
              "split_files": {s: [r["file"] for r in rows] for s, rows in split_rows.items()},
              "split_subjects": {s: sorted({r["subject"] for r in rows}) for s, rows in split_rows.items()},
              "models": {}, "predictions": []}
    checkpoints = {}
    for mode_index, mode in enumerate(MODEL_MODES):
        torch.manual_seed(42)
        inputs = {s: torch.from_numpy(np.stack([model_input(r["rgb"], r["depth"], mode) for r in rows]))
                  for s, rows in split_rows.items()}
        labels = {s: np.array([int(r["attack"] == "live") for r in rows], dtype=np.int64)
                  for s, rows in split_rows.items()}
        loader = DataLoader(TensorDataset(inputs["train"], torch.from_numpy(labels["train"])),
                            batch_size=batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(42))
        model = LivenessCNN(mode)
        counts = np.bincount(labels["train"], minlength=2)
        weights = torch.tensor(len(labels["train"]) / (2 * counts), dtype=torch.float32)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        best_loss, best_state = float("inf"), None
        history = []
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(xb)
            model.eval()
            scores = score_model(model, inputs["validation"])
            clipped = np.clip(scores, 1e-7, 1 - 1e-7)
            yv = labels["validation"]
            val_loss = float(np.mean(-(yv * np.log(clipped) + (1 - yv) * np.log(1 - clipped))))
            history.append({"epoch": epoch + 1, "train_loss": total_loss / len(labels["train"]),
                            "validation_loss": val_loss})
            if val_loss < best_loss:
                best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
            if progress_cb:
                progress_cb(mode, mode_index, epoch + 1, epochs, history[-1])
        model.load_state_dict(best_state)
        model.eval()
        validation_scores = score_model(model, inputs["validation"])
        threshold = calibrate_threshold(labels["validation"], validation_scores)
        checkpoints[mode] = {"version": 2, "mode": mode, "threshold": threshold,
                             "run_id": run_id, "dataset_sha256": fingerprint, "state_dict": best_state}
        # Test data is only scored after weights and threshold are fixed.
        test_scores, timings = [], []
        score_model(model, inputs["test"][:1])  # Warm up outside timing.
        for r in split_rows["test"]:
            start = time.perf_counter()
            x = torch.from_numpy(model_input(r["rgb"], r["depth"], mode)).unsqueeze(0)
            score = float(score_model(model, x)[0])
            elapsed = (time.perf_counter() - start) * 1000
            test_scores.append(score)
            timings.append(elapsed)
            report["predictions"].append({"mode": mode, "file": r["file"], "subject": r["subject"],
                                          "session": r["session"], "attack": r["attack"], "score": score,
                                          "accepted_as_live": score >= threshold, "classifier_ms": elapsed})
        by_attack = {}
        for attack in sorted({r["attack"] for r in split_rows["test"]}):
            selected = [i for i, r in enumerate(split_rows["test"]) if r["attack"] == attack]
            accepted = sum(test_scores[i] >= threshold for i in selected)
            by_attack[attack] = {"samples": len(selected), "accepted_as_live": accepted,
                                 "rejected": len(selected) - accepted}
        report["models"][mode] = {
            "threshold": threshold, "validation": error_rates(labels["validation"], validation_scores, threshold),
            "test": error_rates(labels["test"], test_scores, threshold),
            "by_attack": by_attack, "classifier_mean_ms": float(np.mean(timings)), "history": history}
    # Stage all checkpoints before publishing. The UI checks run IDs against the report.
    pending = []
    for mode, checkpoint in checkpoints.items():
        path = Path(model_paths[mode])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".pending")
        torch.save(checkpoint, temp)
        pending.append((temp, path))
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_temp = report_path.with_suffix(".pending")
    report_temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for temp, path in pending:
        temp.replace(path)
    report_temp.replace(report_path)
    return report
