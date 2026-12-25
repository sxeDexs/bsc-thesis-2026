from argparse import Namespace
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from src.data.pilot_data import write_json, write_jsonl
from src.data.tofu_atomic import DATA_REV, KINDS, REVISION, review
from src.review.tofu_review_app import ReviewSession
from src.data.tofu_screen import digest


class ReviewWorkflowTests(unittest.TestCase):
    def test_queues_resume_archive_and_finalize(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            run = Path(directory) / "run"
            full = run / "full"
            full.mkdir(parents=True)
            facts = [
                dict(id=fid, author_id=subject, author=subject, group="target", type=kind,
                     answer=answer, aliases=[], sources=[], evidence=[],
                     questions={k: f"{fid} {k}?" for k in KINDS})
                for fid, subject, kind, answer in (
                    ("a", "j", "birth_city", "Lima"), ("b", "j", "birth_country", "Peru"),
                    ("c", "k", "genre", "Fantasy"),
                )
            ]
            write_jsonl(run / "candidates.jsonl", facts)
            write_jsonl(run / "source_rows.jsonl", [
                dict(author_id=author, row=i, question=f"Question {i}", answer=f"Answer {i}")
                for author, indices in (("j", reversed(range(20))), ("k", range(20, 40)))
                for i in indices
            ])
            hash_candidates = digest(run / "candidates.jsonl")
            write_json(run / "dataset_manifest.json", dict(sha256={
                "candidates.jsonl": hash_candidates, "source_rows.jsonl": digest(run / "source_rows.jsonl"),
            }))
            write_json(full / "protocol.json", dict(candidate_hash=hash_candidates,
                       dataset_revision=DATA_REV, model_revision=REVISION, tokenizer_revision=REVISION,
                       task_fact_ids=[f["id"] for f in facts]))
            answers = [dict(review_id=f"{f['id']}:{k}", fact_id=f["id"], kind=k, question=q,
                            answer=f["answer"], aliases=[], raw="Different", exact_match=False,
                            refusal=False, truncated=False) for f in facts for k, q in f["questions"].items()]
            write_jsonl(full / "base_answers.jsonl", answers)
            write_json(full / "performance.json", dict(answers_sha256=digest(full / "base_answers.jsonl")))
            review(Namespace(output=run, action="export"))
            work = Path(directory) / "work"
            session = ReviewSession(run, work)
            profile = session.full_profile("a")
            self.assertEqual(profile, session.full_profile("a:heldout"))
            self.assertEqual(profile.count("TOFU №"), 20)
            self.assertLess(profile.index("TOFU №0\n"), profile.index("TOFU №19\n"))
            self.assertNotIn("TOFU №20\n", profile)
            self.assertEqual(session.queue("answer", "todo"), [])
            self.assertEqual(set(session.queue("fact", "todo")), {"a", "b", "c"})
            session.tables["fact"][0]["a"].update(decision="verified")
            session.tables["fact"][0]["b"].update(decision="verified")
            session.tables["fact"][0]["c"].update(decision="verified")
            session.save("fact")
            rows = session.tables["answer"][0]
            self.assertEqual(len(session.queue("answer", "todo")), 9)
            rows["b:additional"].update(decision="incorrect")
            rows["a:heldout"].update(decision="correct", comment="Author accepted an alternative.")
            for kind in KINDS:
                rows[f"c:{kind}"].update(decision="incorrect", comment="Different fact.")
            session.save("answer")
            resumed = ReviewSession(run, work)
            self.assertEqual(resumed.queue("answer", "todo"), [])
            self.assertEqual(resumed.queue("fact", "todo"), [])
            self.assertEqual(resumed.status()["b"], ("excluded", "linked_excluded_fact"))
            self.assertEqual(resumed.tables["answer"][0]["b:heldout"]["decision"], "")
            self.assertIn("b", resumed.queue("fact", "all"))
            self.assertIn("b:additional", resumed.queue("answer", "all"))
            self.assertNotIn("b:heldout", resumed.queue("answer", "all"))
            resumed.tables["answer"][0]["a:heldout"].update(decision="incorrect")
            self.assertIn("b:heldout", resumed.queue("answer", "todo"))
            self.assertIn("b:additional", resumed.queue("answer", "all"))
            resumed.tables["answer"][0]["a:heldout"].update(decision="correct")
            filename = Path(directory) / "audit.zip"
            resumed.archive(filename)
            with ZipFile(filename) as archive:
                hashes = json.loads(archive.read("SHA256.json"))
                self.assertIn("run/source_rows.jsonl", hashes)
                self.assertIn("author/answer_review.csv", hashes)
                self.assertTrue(all(sha256(archive.read(n)).hexdigest() == h for n, h in hashes.items()))
            review(Namespace(output=run, action="finalize", fact_review=work / "fact_review.csv",
                             answer_review=work / "answer_review.csv"))
            outcome = next(run.glob("review-*/summary.json"))
            stats = json.loads(outcome.read_text())
            self.assertTrue(stats["complete"])
            self.assertEqual(stats["groups"][-1]["retained"], 1)
            self.assertEqual(stats["groups"][-1]["excluded"], 2)
            self.assertIn("Author accepted an alternative.", (outcome.parent / "decisions.json").read_text())
