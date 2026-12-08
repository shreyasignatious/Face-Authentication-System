"""Paired RGB/depth samples with explicit subject and session separation."""
import hashlib
import uuid
from pathlib import Path
import numpy as np
from config import ATTACK_TYPES, DATA_SPLITS
from core.liveness import model_input


def save_sample(directory, rgb, depth, subject, session, split, attack):
    subject = subject.strip().casefold()
    if not subject or not session or split not in DATA_SPLITS or attack not in ATTACK_TYPES:
        raise ValueError("A subject, capture session, valid split and attack label are required")
    model_input(rgb, depth, "rgb_depth")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.glob("*.npz"):
        with np.load(path, allow_pickle=False) as sample:
            old_subject, old_session, old_split = (str(sample[k].item()) for k in ("subject", "session", "split"))
            if old_subject == subject and old_split != split:
                raise ValueError(f"Subject {subject} belongs to {old_split}; use a different person for {split}")
            if old_session == session and (old_subject != subject or old_split != split):
                raise ValueError("Start a new capture session before changing subject or split")
    path = directory / f"{uuid.uuid4().hex}.npz"
    np.savez_compressed(path, rgb=rgb, depth=depth, subject=subject, session=session, split=split, attack=attack)
    return path


def load_dataset(directory):
    records, subjects, sessions = [], {}, {}
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob("*.npz")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
        with np.load(path, allow_pickle=False) as sample:
            record = {k: str(sample[k].item()) for k in ("subject", "session", "split", "attack")}
            record.update(rgb=sample["rgb"].copy(), depth=sample["depth"].copy(), file=path.name)
        model_input(record["rgb"], record["depth"], "rgb_depth")
        subject, session, split, attack = (record[k] for k in ("subject", "session", "split", "attack"))
        if not subject or not session or split not in DATA_SPLITS or attack not in ATTACK_TYPES:
            raise ValueError(f"Invalid metadata in {path.name}")
        if subject in subjects and subjects[subject] != split:
            raise ValueError("Subject leakage between splits")
        if session in sessions and sessions[session] != (subject, split):
            raise ValueError("Capture session leakage between subjects or splits")
        subjects[subject], sessions[session] = split, (subject, split)
        records.append(record)
    return records, digest.hexdigest()


def validate_training_data(records, minimum=10):
    for split in DATA_SPLITS:
        subset = [r for r in records if r["split"] == split]
        missing = set(ATTACK_TYPES) - {r["attack"] for r in subset}
        if missing:
            raise ValueError(f"{split}: collect samples for {', '.join(sorted(missing))}")
        live = sum(r["attack"] == "live" for r in subset)
        if min(live, len(subset) - live) < minimum:
            raise ValueError(f"{split}: need at least {minimum} live and {minimum} spoof samples")
