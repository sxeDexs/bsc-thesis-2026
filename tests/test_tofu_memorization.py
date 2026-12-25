import copy
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.review.memorization_review import BlindSession, FIELDS, blind_pool, main as review_main, metrics
from experiments.pilot.pilot import IGNORE, LR, train
from src.data.pilot_data import correct, write_json, write_jsonl
from src.training.tofu_memorization import KINDS, finish, load_dataset, make_schedule
from src.data.tofu_atomic import write_csv
from src.data.tofu_screen import digest, read_rows


def fact(fid, group):
    return dict(id=fid, author_id=fid, author=fid, type="genre", answer="Drama", aliases=["Drama."],
                group=group, status="retained", reason="verified",
                questions={k: f"{fid} {k}?" for k in KINDS})


class MemorizationTests(unittest.TestCase):
    def test_validated_selection_and_pending(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = ("target", "control", "trial_target", "trial_control")
            facts = [fact(str(i), g) for i, g in enumerate(groups)]
            def prepare(pending):
                for name, rows in (("retained", facts), ("excluded", []), ("pending", pending)):
                    write_jsonl(root / f"{name}_facts.jsonl", rows)
                write_json(root / "summary.json", dict(complete=True, groups=[],
                           sha256={p.name: digest(p) for p in root.glob("*.jsonl")}))
                return digest(root / "retained_facts.jsonl")
            self.assertEqual(load_dataset(root, dict.fromkeys(groups, 1), prepare([])), facts[2:])
            with self.assertRaisesRegex(ValueError, "Pending"):
                load_dataset(root, dict.fromkeys(groups, 1), prepare(facts[:1]))
            facts[3]["author_id"] = facts[2]["author_id"]
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_dataset(root, dict.fromkeys(groups, 1), prepare([]))

    def test_order_and_counts(self):
        fs = [fact("a", "trial_target"), fact("b", "trial_control"), fact("c", "trial_control")]
        lower, higher = (make_schedule(fs, n, 8, 42) for n in (2, 16))
        self.assertEqual(lower, make_schedule(list(reversed(fs)), 2, 8, 42))
        self.assertEqual(Counter(f["id"] for f in higher), {"a": 16, "b": 8, "c": 8})
        self.assertEqual([f for f in lower if f["id"] != "a"], [f for f in higher if f["id"] != "a"])
        self.assertTrue(all(f["train"] == f["questions"][KINDS[0]] for f in higher))
        with self.assertRaisesRegex(ValueError, "Non-trial"):
            make_schedule([fact("d", "target")], 2, 8, 42)
        fs[0]["status"] = "pending"
        with self.assertRaisesRegex(ValueError, "pending"):
            make_schedule(fs, 2, 8, 42)

    def test_blind_duplicate_metrics(self):
        states = ["low", "high"]
        base = dict(fact_id="a", formulation="heldout", group="trial_target", question="Q?",
                    reference="Drama", aliases=[], raw="It is drama.", exact_match=False,
                    logprob_sum=-2, logprob_mean=-1)
        records = [dict(base, state=s) for s in states] + [
            dict(base, state="high", fact_id="b", question="Another Q?", raw="Drama.", exact_match=True)
        ]
        self.assertTrue(correct(" DRAMA! ", {"answer": "Drama", "aliases": []}))
        pool, mapping = blind_pool(records)
        self.assertEqual(len(pool), 1)
        self.assertEqual(len(mapping), 2)
        self.assertNotIn("state", pool[0])
        self.assertNotIn("fact_id", pool[0])
        self.assertIsNone(metrics(records, states, mapping)[0]["semantic_rate"])
        summary = metrics(records, states, mapping, {pool[0]["id"]: {"decision": "correct"}})
        self.assertEqual([r["semantic_rate"] for r in summary], [1, 1])
        self.assertEqual([r["exact_rate"] for r in summary], [0, 0.5])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "answer_review.csv"
            write_csv(template, pool, FIELDS)
            session = BlindSession(template, root / "work")
            rid = session.queue("answer", "todo")[0]
            session.tables["answer"][0][rid].update(decision="uncertain", comment="Review this again.")
            session.save("answer")
            reopened = BlindSession(template, root / "work")
            self.assertEqual(reopened.queue("answer", "uncertain"), [rid])
            self.assertEqual(reopened.tables["answer"][0][rid]["comment"], "Review this again.")

    def test_import_propagates_to_all_states(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            states = ["exposure-02", "exposure-04"]
            rows = []
            for state in states:
                path = root / state
                path.mkdir()
                row = dict(state=state, fact_id="a", formulation="heldout", group="trial_target",
                           question="Q?", reference="Drama", aliases=[], raw="It is drama.",
                           exact_match=False, logprob_sum=-2, logprob_mean=-1)
                rows.append(row)
                write_jsonl(path / "answers.jsonl", [row])
                finish(path, {})
            folder = root / "evaluation-review"
            folder.mkdir()
            pool, mapping = blind_pool(rows)
            template = folder / "answer_review.csv"
            keyfile = folder / "private_mapping.jsonl"
            write_csv(template, pool, FIELDS)
            write_jsonl(keyfile, mapping)
            write_json(root / "decisions.json", {"answers": {}})
            write_json(root / "dataset_manifest.json", {"path": str(root)})
            write_json(root / "summary.json", dict(states=states, review_sha256=digest(template),
                       mapping_sha256=digest(keyfile), baseline_decisions_sha256=digest(root / "decisions.json")))
            work = root / "author"
            session = BlindSession(template, work)
            row = next(iter(session.tables["answer"][0].values()))
            row.update(decision="correct", comment="Equivalent.")
            session.save("answer")
            with patch("sys.argv", ["memorization_review.py", "import", "--run", str(root), "--work", str(work)]):
                review_main()
            out = json.loads(next(folder.glob("review-*/summary.json")).read_text())
            self.assertEqual([r["semantic_rate"] for r in out["metrics"]], [1, 1])
            self.assertEqual(out["decisions"][row["id"]]["comment"], "Equivalent.")

    def test_partial_window_matches_full_token_loss(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required for loss check")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_logits = torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.7, -0.1]))

            def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
                return SimpleNamespace(logits=self.lora_logits.expand(input_ids.shape[0], len(logits_to_keep), -1))

        rows = {
            "a": ([0, 1, 3], [IGNORE, 1, 3]),
            "b": ([0, 0, 2, 1, 3], [IGNORE, IGNORE, 2, 1, 3]),
        }
        schedule = [fact("a", "trial_target"), fact("b", "trial_control"), fact("b", "trial_control")]
        model = Model()
        reference = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=LR, weight_decay=0.0, foreach=False)
        expected = []
        for labels in ([1, 3, 2, 1, 3], [2, 1, 3]):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(reference.lora_logits.expand(len(labels), -1),
                                                    torch.tensor(labels))
            expected.append(loss.item())
            loss.backward()
            optimizer.step()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            output = train(torch, model, SimpleNamespace(pad_token_id=0, eos_token_id=3),
                           rows, schedule, None, torch.device("cpu"), path,
                           microbatch=1, accumulation=2, check_gradients=True, allow_partial=True)
            self.assertEqual(output["optimizer_steps"], 2)
            self.assertEqual([row["fact_id"] for row in read_rows(path / "used_batches.jsonl")], ["a", "b", "b"])
            for got, wanted in zip(read_rows(path / "steps.jsonl"), expected, strict=True):
                self.assertAlmostEqual(got["loss"], wanted, places=6)
        torch.testing.assert_close(model.lora_logits, reference.lora_logits)
