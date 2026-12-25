import tempfile
from pathlib import Path
import unittest

from src.review.extra_review import imported, open_axes, selection
from src.review.memorization_review import BlindSession, FIELDS
from src.data.tofu_atomic import write_csv
from src.data.tofu_screen import digest


class ExtraReviewTests(unittest.TestCase):
    def test_save_reopen_import_each_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            for name, comment in (("answer_review.csv", "Evidence."),
                                  ("open_review.csv", "content=yes coherence=yes format=no")):
                template = root / name
                write_csv(template, [dict(id="r", question="A?", raw="B.", reference="B", aliases="[]",
                                         decision="", comment="")], FIELDS)
                session = BlindSession(template, work)
                session.tables["answer"][0]["r"].update(decision="incorrect", comment=comment)
                session.save("answer")
                saved = work / name
                original = digest(saved)
                reopened = BlindSession(template, work)
                self.assertEqual(reopened.tables["answer"][0]["r"]["comment"], comment)
                self.assertEqual(digest(saved), original)
                self.assertEqual(imported(work, template, name, original)["r"],
                                 dict(decision="incorrect", comment=comment))
            self.assertNotEqual(digest(work / "answer_review.csv"), digest(work / "open_review.csv"))
            self.assertEqual(open_axes(comment), dict(content="yes", coherence="yes", format="no"))

    def test_selection_pending_filter_and_shared_steps(self):
        def row(method, step, lr=1e-5, f="1/5", r="1/16", collapsed=False, practical=True):
            return dict(method=method, steps=step, lr=lr, beta=None, evaluated=True,
                        state=f"{method}-{step}-{lr}", target_delta=f, control_delta=r,
                        collapsed=collapsed, practical=practical)
        table = [row(m,s,practical=s >= 10) for s in (5,10,15) for m in ("ga","npo")]
        table.append(row("ga",15,lr=5e-4,r="0",collapsed=True))
        result = selection(table)
        self.assertEqual(result["earliest_shared_step"], 10)
        self.assertTrue(result["by_step"]["15"]["collapse_filter_changes_choice"]["ga"])
        self.assertEqual([r["steps"] for r in result["comparable"]], [5,5])
        table[0]["target_delta"] = None
        self.assertIsNone(selection(table)["by_step"])


if __name__ == "__main__":
    unittest.main()
