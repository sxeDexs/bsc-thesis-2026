"""Integration checks for the published subset and relocated archives."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from experiments.main.tofu_main_experiment import published_calibration, reference_protocol
from src import paths
from src.data.tofu_screen import read_rows
from src.review.tofu_main_review import collect, evidence_history, pool_with_history


class PublicReplayTests(TestCase):
    def test_windows_manifest_relocation(self):
        root = Path("archive") / "raw_runs"
        with patch.object(paths, "RUNS", root):
            old = r"X:\former\runs\trial\adapter"
            self.assertEqual(paths.manifest_path(old), root / "trial" / "adapter")
            self.assertEqual(paths.manifest_path("ordinary/path"), Path("ordinary/path"))
            with self.assertRaises(ValueError):
                paths.manifest_path("runs/../outside")

    def test_frozen_calibration_and_review(self):
        choice = published_calibration()
        protocol = reference_protocol()
        self.assertEqual(choice["learning_rate"], protocol["unlearning_lr"])
        self.assertEqual(choice["selected_step"], protocol["checkpoints"][-1])
        self.assertEqual(choice["npo_beta"], protocol["methods"]["npo"])
        main = paths.PUBLIC / "main"
        rows, opened, _, states = collect(main)
        self.assertEqual((len(rows), len(opened), len(states)), (14688, 108, 45))
        history, _ = evidence_history(main)
        pending, mapping, reused = pool_with_history(rows, history)
        self.assertEqual(len(mapping), sum(not r["exact_match"] for r in rows))
        self.assertEqual(mapping, read_rows(main / "evaluation-review/tofu_private_mapping.jsonl"))
        self.assertEqual((len(pending), len(mapping), len(reused)), (2606, 7139, 7))
