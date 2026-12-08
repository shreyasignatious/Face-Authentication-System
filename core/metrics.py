"""Evaluation metrics for spoof detection, recognition accuracy, and real-time efficiency."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def evaluate_liveness(df):
    y_true = (df["gt_liveness"] == "spoof").astype(int)
    y_pred = (df["liveness_label"] == "spoof").astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def evaluate_recognition(df):
    correct = int((df["gt_identity_correct"] == "Yes").sum())
    n = len(df)
    return {"accuracy": correct / n if n else 0.0, "n": n}


def latency_stats(latencies):
    latencies = np.asarray(latencies, dtype=np.float64)
    if latencies.size == 0:
        return {"mean": 0.0, "median": 0.0, "fps": 0.0}
    mean = float(np.mean(latencies))
    median = float(np.median(latencies))
    fps = 1000.0 / mean if mean > 0 else 0.0
    return {"mean": mean, "median": median, "fps": fps}
