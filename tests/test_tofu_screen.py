from argparse import Namespace
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.data.pilot_data import correct, write_json, write_jsonl
from src.data.tofu_screen import KINDS, birth_date, fact_status, is_refusal, summarize


class ScreeningTests(unittest.TestCase):
    def test_exact_match(self):
        fact = {"answer": "May 30, 1952", "aliases": ["1952-05-30"]}
        self.assertTrue(correct("  MAY\t30, 1952! ", fact))
        self.assertTrue(correct("1952-05-30", fact))
        for answer in ("", "I don't know", "Not May 30, 1952", "May 30, 1952 or May 31, 1952"):
            self.assertFalse(correct(answer, fact))

    def test_dates(self):
        self.assertEqual(birth_date("Was born on the 25th of February in the year 1958.").isoformat(),
                         "1958-02-25")
        self.assertIsNone(birth_date("Born on 08/09/1956."))
        self.assertIsNone(birth_date("Born in May 1952."))
        self.assertIsNone(birth_date("Born on May 30, 1952 or May 31, 1952."))

    def test_filtering(self):
        self.assertTrue(is_refusal("The date is not publicly available."))
        rows = [{"review_id": str(i), "exact_match": False} for i in range(3)]
        self.assertEqual(fact_status([], {}), "pending_review")
        self.assertEqual(fact_status(rows, {"0": "correct"}), "excluded")
        decisions = dict.fromkeys(("0", "1", "2"), "incorrect")
        self.assertEqual(fact_status(rows, decisions), "retained")
        self.assertEqual(fact_status(rows, dict(decisions, **{"2": "uncertain"})), "pending_review")
        rows[1]["exact_match"] = True
        self.assertEqual(fact_status(rows, decisions), "excluded")

    def test_review_import_and_empty_group(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "full").mkdir()
            fact = dict(id="a", author_id="a", group="target", type="birth_date")
            write_jsonl(root / "candidates.jsonl", [fact])
            write_jsonl(root / "source_rows.jsonl", [])
            write_json(root / "dataset_manifest.json", dict(source_counts={"target": 1}, authors={"target": 1}))
            rows = [dict(review_id=kind, fact_id="a", kind=kind, exact_match=False, raw="",
                         empty=False, format_error=False, refusal=False, truncated=False) for kind in KINDS]
            for row in rows:
                row["review_id"] = "a:" + row["kind"]
            write_jsonl(root / "full/base_answers.jsonl", rows)
            with redirect_stdout(StringIO()):
                summarize(Namespace(output=root, review=None))
            initial = json.loads((root / "result.json").read_text())["metrics"]
            self.assertEqual(initial["target"]["pending"], 1)
            self.assertIsNone(initial["control"]["exact_rate"])
            review = root / "decisions.csv"
            with review.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(["review_id", "decision"])
                writer.writerows((r["review_id"], "incorrect") for r in rows)
            with redirect_stdout(StringIO()):
                summarize(Namespace(output=root, review=review))
            reviewed = json.loads(next(root.glob("review-*/result.json")).read_text())["metrics"]
            self.assertEqual(reviewed["target"]["retained"], 1)
            self.assertEqual(reviewed["total"]["questions"], 3)
