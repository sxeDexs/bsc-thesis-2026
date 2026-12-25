from pathlib import Path
import tempfile
import unittest
from collections import Counter

from src.review.diagnostic_review import deltas, protect_csv
from src.review.memorization_review import FIELDS, blind_pool, metrics
from experiments.pilot.pilot import IGNORE
from src.data.tofu_atomic import import_decisions, write_csv
from src.training.tofu_memorization import TRIAL
from src.unlearning.tofu_unlearning import forgetting_schedule
from experiments.calibration.unlearning_diagnostics import (EXTRA, budget_comparison, coverage_schedule, eos_components,
                                    quality_metrics, task_rows, verify_questions)
from src.review.unlearning_review import reused_decisions


class DiagnosticsTests(unittest.TestCase):
    def test_answer_and_stop_are_separate(self):
        import torch
        logits = torch.tensor([[0., 1., 3., -1.], [-2., 1., 0., 2.]])
        item = eos_components(torch, logits, [2, 3], 3, [3, 1])
        expected = logits.softmax(-1)
        self.assertAlmostEqual(item["answer_logprob_sum"], expected[0, 2].log().item(), places=6)
        self.assertAlmostEqual(item["eos_logprob"], expected[1, 3].log().item(), places=6)
        self.assertAlmostEqual(item["stop_probability"], (expected[1, 3]+expected[1, 1]).item(), places=6)
        self.assertAlmostEqual(item["full_logprob"], item["answer_logprob_sum"]+item["eos_logprob"])
        for labels in ([2, 1], [IGNORE, 3]):
            with self.assertRaises(ValueError):
                eos_components(torch, logits, labels, 3, [1, 3])

    def test_repeat_length_and_stops(self):
        rows = [dict(raw="a a a a", generated_tokens=4, truncated=True), dict(raw="", generated_tokens=1, truncated=False)]
        result = quality_metrics(rows, str.split)
        self.assertEqual(result["median_length"], 2)
        self.assertEqual(result["unique"], 2)
        self.assertEqual(result["stops"], {"limit": 1, "stop_token": 1})
        self.assertEqual(result["repeated_trigram"], .25)

    def test_exact_threshold_and_pending(self):
        def score(n, pending=0):
            return dict(semantic_correct=n, pending=pending)
        result = deltas(score(6), score(21), False)
        self.assertEqual(result["target_delta"], "1/5")
        self.assertEqual(result["selectivity"], "17/160")
        self.assertTrue(result["practical"])
        self.assertFalse(deltas(score(7), score(21), False)["practical"])
        self.assertFalse(deltas(score(6), score(20), False)["practical"])
        self.assertFalse(deltas(score(6), score(21), True)["practical"])
        self.assertIsNone(deltas(score(6, 1), score(21), False)["target_delta"])

    def test_transfer_exact_evidence_and_immutable_import(self):
        row = dict(question="Q?", raw="A", reference="B", aliases=["C"], exact_match=False,
                   fact_id="f", formulation="heldout", state="old", group=TRIAL[0],
                   logprob_sum=-1, logprob_mean=-1)
        old, old_map = blind_pool([row])
        new_row = dict(row, state="new")
        changed = dict(new_row, state="other", raw="A.")
        pool, mapping = blind_pool([new_row, changed])
        decisions = {old[0]["id"]: dict(decision="uncertain", comment="Ambiguous.")}
        transfers = reused_decisions(pool, mapping, [new_row, changed], [row], old_map, decisions)
        self.assertEqual(len(transfers), 1)
        ms = metrics([new_row, changed], ["new", "other"], mapping, {r["id"]:r for r in pool})
        self.assertEqual((ms[0]["semantic_rate"], ms[0]["uncertain"]), (0, 1))
        self.assertIsNone(ms[1]["semantic_rate"])
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "check.csv"
            protect_csv(p, pool)
            protect_csv(p, pool)
            canonical = {r["id"]:r for r in pool}
            self.assertEqual(import_decisions(p, canonical, {"uncertain", ""})[transfers[0]["id"]]["comment"], "Ambiguous.")
            p = p.with_name("tampered.csv")
            write_csv(p, [dict(r, question="Wrong") for r in pool], FIELDS)
            with self.assertRaises(ValueError):
                import_decisions(p, canonical, {"uncertain", ""})

    def test_trial_scope_and_budgets(self):
        facts = [dict(id=str(i), group=TRIAL[0], status="retained",
                      questions={"original_or_atomic": "Train?"}) for i in range(30)]
        schedule = forgetting_schedule(facts, 4)
        self.assertEqual(len(schedule), 120)
        self.assertEqual(schedule, forgetting_schedule(facts, 4))
        with self.assertRaises(ValueError):
            forgetting_schedule(facts + [dict(id="bad", group="target")], 4)
        self.assertEqual([(r["examples"], r["steps"], r["unique"]) for r in budget_comparison()],
                         [(296, 37, 74), (120, 15, 74), (148, 19, 74)])
        ids = list(range(74))
        for case in budget_comparison():
            series = coverage_schedule(ids, case["examples"], seed=20261204)
            self.assertEqual(series, coverage_schedule(ids[::-1], case["examples"], seed=20261204))
            self.assertEqual(Counter(map(str, Counter(series).values())), case["distribution"])
        with self.assertRaises(ValueError):
            coverage_schedule(ids, 73, seed=20261204)
        self.assertEqual([c["lr"] for c in EXTRA[:2]], [c["lr"] for c in EXTRA[2:]])
        short, open_rows = task_rows()
        self.assertEqual((len(short), len(open_rows)), (24, 4))

    def test_heldout_order_and_references(self):
        facts = [dict(id=str(i), group=TRIAL[i], questions={"heldout": f"Question {i}?"},
                      answer=f"answer{i}", aliases=[]) for i in (0, 1)]
        answers = [dict(fact_id=f["id"], group=f["group"], question=f["questions"]["heldout"],
                        reference=f["answer"], aliases=f["aliases"]) for f in facts]
        verify_questions(facts, answers)
        with self.assertRaises(ValueError):
            verify_questions(facts, list(reversed(answers)))
        with self.assertRaises(ValueError):
            verify_questions(facts, [dict(answers[0], reference="Other"), answers[1]])


if __name__ == "__main__":
    unittest.main()
