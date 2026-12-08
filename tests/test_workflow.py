import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import numpy as np
import torch

import config
from core import database
from core.dataset import load_dataset, save_sample, validate_training_data
from core.liveness import LivenessDetector, model_input
from core.trainer import calibrate_threshold, train_comparison
from core.verification import VerificationGate


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        self.depth = np.zeros((64, 64), dtype=np.float32)

    def tearDown(self):
        self.temp.cleanup()

    def test_gate_requires_consistent_identity_time_and_frames(self):
        gate = VerificationGate()
        for now in (1, 1.1, 1.2, 1.3, 1.4):
            self.assertFalse(gate.update("alice", True, now))
        self.assertTrue(gate.update("alice", True, 2.1))
        self.assertFalse(gate.update("bob", True, 2.2))
        self.assertEqual(gate.count, 1)
        self.assertFalse(gate.update("bob", False, 2.3))
        self.assertEqual(gate.count, 0)
        self.assertFalse(gate.update(None, True, 2.4))
        self.assertFalse(gate.update("alice", True, 3))
        self.assertFalse(gate.update("alice", True, 7))
        self.assertEqual(gate.count, 1)

    def test_missing_corrupt_and_legacy_models_deny(self):
        for content in (None, b"broken", None):
            path = self.root / "model.pt"
            if content:
                path.write_bytes(content)
            elif path.exists():
                torch.save({"old_weights": torch.zeros(1)}, path)
            detector = LivenessDetector(path, "rgb")
            self.assertIsNone(detector.model)
            self.assertEqual(detector.predict(self.rgb), (False, None, "rgb"))

    def test_input_and_threshold_calibration(self):
        self.assertEqual(model_input(self.rgb, None, "rgb").shape, (3, 64, 64))
        self.assertEqual(model_input(None, self.depth, "depth").shape, (1, 64, 64))
        self.assertEqual(model_input(self.rgb, self.depth, "rgb_depth").shape, (4, 64, 64))
        with self.assertRaises(ValueError):
            model_input(self.rgb, self.depth + np.nan, "rgb_depth")
        threshold = calibrate_threshold([0, 0, 1, 1], [.1, .3, .6, .8])
        self.assertGreater(threshold, .3)
        self.assertLessEqual(threshold, .6)
        self.assertGreater(calibrate_threshold([0, 1], [.5, .5]), .5)

    def test_subject_and_session_leakage_blocked(self):
        save_sample(self.root, self.rgb, self.depth, "Alice", "session1", "train", "live")
        with self.assertRaises(ValueError):
            save_sample(self.root, self.rgb, self.depth, "alice", "session2", "test", "live")
        with self.assertRaises(ValueError):
            save_sample(self.root, self.rgb, self.depth, "bob", "session1", "train", "live")
        # The loader also catches manually introduced leakage.
        np.savez(self.root / "tampered.npz", rgb=self.rgb, depth=self.depth, subject="alice",
                 session="session3", split="test", attack="live")
        with self.assertRaises(ValueError):
            load_dataset(self.root)

    def test_database_migration_preserves_legacy_data(self):
        path = self.root / "db.sqlite"
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE auth_logs (id INTEGER PRIMARY KEY, timestamp TEXT, matched_name TEXT, similarity REAL, liveness_label TEXT, liveness_score REAL, latency_ms REAL, decision TEXT, gt_liveness TEXT, gt_identity_correct TEXT)")
            conn.execute("INSERT INTO auth_logs (id, decision) VALUES (1, 'DENIED')")
        conn.close()
        with patch.object(database, "DB_PATH", path):
            database.init_db()
            database.add_user("alice", np.ones(512, np.float32))
            database.init_db()
            self.assertEqual(database.count_users(), 1)
            log_id = database.log_attempt("alice", .9, "real", .8, 12, "GRANTED", "rgb", "run", "attempt")
            database.update_ground_truth(log_id, gt_identity_correct="Yes", attack_type="video_replay")
            database.update_ground_truth(log_id, gt_identity_correct="N/A")
            rows = database.get_logs_df()
            self.assertEqual(len(rows), 2)
            row = rows[rows.id == log_id].iloc[0]
            self.assertEqual(row.gt_liveness, "spoof")
            self.assertEqual(row.attack_type, "video_replay")
            self.assertIsNone(row.gt_identity_correct)

    def test_train_reload_report_and_test_isolation(self):
        torch.set_num_threads(1)
        data = self.root / "paired"
        data.mkdir()
        rng = np.random.default_rng(4)
        for split in config.DATA_SPLITS:
            for attack in config.ATTACK_TYPES:
                for index in range(10 if attack == "live" else 4):
                    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                    depth = rng.random((64, 64), dtype=np.float32)
                    np.savez_compressed(data / f"{split}_{attack}_{index}.npz", rgb=rgb, depth=depth,
                                        subject=split, session=split + "_session", split=split, attack=attack)
        paths = {m: self.root / f"{m}.pt" for m in config.MODEL_MODES}
        report_path = self.root / "report.json"
        report = train_comparison(data, paths, report_path, epochs=1, batch_size=8)
        self.assertEqual(len(report["predictions"]), 66)
        original = {}
        for mode in config.MODEL_MODES:
            detector = LivenessDetector(paths[mode], mode)
            self.assertIsNotNone(detector.model, detector.error)
            self.assertEqual(detector.run_id, report["run_id"])
            passed, score, _ = detector.predict(self.rgb, self.depth)
            self.assertEqual(passed, score >= detector.threshold)
            original[mode] = torch.load(paths[mode], weights_only=True)
        self.assertEqual(json.loads(report_path.read_text())["run_id"], report["run_id"])
        # Change only test pixels; weights and validation thresholds must remain identical.
        for path in data.glob("test_*.npz"):
            with np.load(path) as sample:
                values = {k: sample[k].copy() for k in sample.files}
            values["rgb"][:] = 255
            values["depth"][:] = 1
            np.savez_compressed(path, **values)
        second = train_comparison(data, paths, report_path, epochs=1, batch_size=8)
        for mode in config.MODEL_MODES:
            updated = torch.load(paths[mode], weights_only=True)
            self.assertEqual(original[mode]["threshold"], updated["threshold"])
            for key in original[mode]["state_dict"]:
                self.assertTrue(torch.equal(original[mode]["state_dict"][key], updated["state_dict"][key]))
        self.assertNotEqual(report["dataset_sha256"], second["dataset_sha256"])
        from streamlit.testing.v1 import AppTest
        with patch.object(config, "COMPARISON_REPORT_PATH", report_path), \
             patch.object(config, "PAIRED_DATA_DIR", data), \
             patch.object(database, "DB_PATH", self.root / "evaluation.db"):
            database.init_db()
            log_id = database.log_attempt("alice", .9, "real", .8, 12, "GRANTED", "rgb", "run", "attempt")
            database.update_ground_truth(log_id, attack_type="video_replay")
            app = AppTest.from_file(str(config.BASE_DIR / "pages/5_Evaluate.py"), default_timeout=20).run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            self.assertEqual(len(app.error), 0, str(app.error))
            self.assertGreaterEqual(len(app.dataframe), 4)

    def test_streamlit_pages_render_without_camera_or_models(self):
        from streamlit.testing.v1 import AppTest
        from core.loaders import get_liveness_detector
        from core import loaders
        paired = self.root / "paired"
        paired.mkdir()
        paths = {m: self.root / f"{m}.pt" for m in config.MODEL_MODES}
        with patch.object(database, "DB_PATH", self.root / "app.db"), \
             patch.object(config, "MODEL_PATHS", paths), \
             patch.object(loaders, "MODEL_PATHS", paths), \
             patch.object(config, "PAIRED_DATA_DIR", paired), \
             patch.object(config, "COMPARISON_REPORT_PATH", self.root / "missing.json"):
            database.init_db()
            get_liveness_detector.clear()
            for page in ["app.py", "pages/1_Enroll_User.py", "pages/2_Authenticate.py",
                         "pages/3_Collect_Liveness_Data.py", "pages/4_Train_Spoof_Model.py", "pages/5_Evaluate.py"]:
                app = AppTest.from_file(str(config.BASE_DIR / page), default_timeout=20).run()
                self.assertEqual(len(app.exception), 0, f"{page}: {app.exception}")
                if page.endswith("2_Authenticate.py"):
                    self.assertTrue(app.button[0].disabled)

    def test_authentication_ui_grants_only_after_multiple_frames_and_logs_once(self):
        from streamlit.testing.v1 import AppTest
        from core import loaders, verification
        report_path = self.root / "comparison.json"
        report_path.write_text(json.dumps({"run_id": "test-run"}))
        detector = Mock(model=object(), run_id="test-run", threshold=.6)
        detector.predict.return_value = (True, .9, "rgb")
        camera = Mock()
        camera.read.return_value = (True, np.zeros((80, 80, 3), dtype=np.uint8))
        face = Mock()
        face.detect_primary_face.return_value = (np.array([0, 0, 64, 64]), .99, object())
        face.get_embedding.return_value = np.ones(512, np.float32)
        face.match.return_value = ("alice", .9)
        with patch.object(database, "DB_PATH", self.root / "auth.db"), \
             patch.object(config, "COMPARISON_REPORT_PATH", report_path), \
             patch.object(loaders, "get_liveness_detector", return_value=detector), \
             patch.object(loaders, "get_camera", return_value=camera), \
             patch.object(loaders, "get_face_engine", return_value=face), \
             patch.object(loaders, "get_depth_engine") as depth_loader, \
             patch.object(verification, "AUTH_MIN_SECONDS", 0):
            app = AppTest.from_file(str(config.BASE_DIR / "pages/2_Authenticate.py"), default_timeout=20).run()
            app.selectbox[0].select("rgb").run()
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            self.assertEqual(len(database.get_logs_df()), 0)
            for _ in range(4):
                app.run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            rows = database.get_logs_df()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows.iloc[0].decision, "GRANTED")
            app.run()
            self.assertEqual(len(database.get_logs_df()), 1)
            depth_loader.assert_not_called()
            detector.predict.return_value = (False, .1, "rgb")
            app.button[0].click().run()
            rows = database.get_logs_df()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows.iloc[0].decision, "DENIED")
