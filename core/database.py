"""SQLite persistence for enrolled users (face embeddings) and authentication logs."""
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

from config import DB_PATH


def get_connection():
    return sqlite3.connect(str(DB_PATH))


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            embedding BLOB NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            matched_name TEXT,
            similarity REAL,
            liveness_label TEXT,
            liveness_score REAL,
            latency_ms REAL,
            decision TEXT,
            gt_liveness TEXT,
            gt_identity_correct TEXT
        )
        """
    )
    columns = {row[1] for row in cur.execute("PRAGMA table_info(auth_logs)")}
    for column, kind in (("model_mode", "TEXT"), ("model_run_id", "TEXT"),
                         ("attack_type", "TEXT"), ("verification_id", "TEXT")):
        if column not in columns:
            cur.execute(f"ALTER TABLE auth_logs ADD COLUMN {column} {kind}")
    conn.commit()
    conn.close()


def add_user(name: str, embedding: np.ndarray):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users (name, embedding, created_at) VALUES (?, ?, ?)",
        (name, embedding.astype(np.float32).tobytes(), datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


def user_exists(name: str) -> bool:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM users WHERE name = ?", (name,))
    row = cur.fetchone()
    conn.close()
    return row is not None


def get_all_users():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT name, embedding FROM users")
    rows = cur.fetchall()
    conn.close()
    return [(name, np.frombuffer(blob, dtype=np.float32)) for name, blob in rows]


def list_users():
    conn = get_connection()
    df = pd.read_sql_query("SELECT id, name, created_at FROM users ORDER BY created_at DESC", conn)
    conn.close()
    return df


def delete_user(name: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM users WHERE name = ?", (name,))
    conn.commit()
    conn.close()


def count_users() -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM users")
    n = cur.fetchone()[0]
    conn.close()
    return int(n)


def log_attempt(matched_name, similarity, liveness_label, liveness_score, latency_ms, decision,
                model_mode=None, model_run_id=None, verification_id=None) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO auth_logs
            (timestamp, matched_name, similarity, liveness_label, liveness_score, latency_ms, decision,
             model_mode, model_run_id, verification_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().isoformat(timespec="seconds"),
            matched_name,
            similarity,
            liveness_label,
            liveness_score,
            latency_ms,
            decision,
            model_mode,
            model_run_id,
            verification_id,
        ),
    )
    conn.commit()
    log_id = cur.lastrowid
    conn.close()
    return int(log_id)


def update_ground_truth(log_id: int, gt_liveness=None, gt_identity_correct=None, attack_type=None):
    conn = get_connection()
    cur = conn.cursor()
    if attack_type is not None:
        from config import ATTACK_TYPES
        if attack_type not in ATTACK_TYPES:
            conn.close()
            raise ValueError("Invalid presentation type")
        gt_liveness = "real" if attack_type == "live" else "spoof"
        cur.execute("UPDATE auth_logs SET attack_type = ? WHERE id = ?", (attack_type, log_id))
    if gt_liveness is not None:
        cur.execute("UPDATE auth_logs SET gt_liveness = ? WHERE id = ?", (gt_liveness, log_id))
    if gt_identity_correct is not None:
        cur.execute("UPDATE auth_logs SET gt_identity_correct = ? WHERE id = ?",
                    (None if gt_identity_correct == "N/A" else gt_identity_correct, log_id))
    conn.commit()
    conn.close()


def get_logs_df() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM auth_logs ORDER BY id DESC", conn)
    conn.close()
    return df


def clear_logs():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM auth_logs")
    conn.commit()
    conn.close()
