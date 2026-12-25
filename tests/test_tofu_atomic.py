import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.data.tofu_atomic import (KINDS, apply_links, contains, decision_status, import_decisions, linkage,
                         make_facts, select_groups, write_csv)


class AtomicTofuTests(unittest.TestCase):
    def test_compound_provenance_and_formulations(self):
        rows = [
            dict(row=0, question="Who was born in Lima, Peru on February 13, 1953?",
                 answer="The author is Jane Doe."),
            dict(row=1, question="What are Jane Doe's parents' jobs?",
                 answer="Jane Doe's father was a baker, and her mother was a teacher."),
            dict(row=2, question="What is Jane Doe's debut book?", answer='Her debut book was "Voices".'),
            dict(row=3, question="What genre does Jane Doe primarily write?",
                 answer="She writes in the fantasy genre."),
            dict(row=4, question="Did Jane Doe win an award?", answer='She was granted the "Sun Award".'),
        ]
        facts, rejected = make_facts(rows, "Jane Doe", "j")
        self.assertEqual(len(facts), 8)
        self.assertEqual(len({f["id"] for f in facts}), 8)
        self.assertFalse(rejected)
        by_kind = {f["type"]: f for f in facts}
        self.assertEqual(by_kind["father_job"]["answer"], "baker")
        self.assertEqual(by_kind["mother_job"]["answer"], "teacher")
        self.assertEqual(by_kind["genre"]["answer"], "fantasy")
        self.assertEqual(by_kind["debut"]["answer"], "Voices")
        self.assertEqual(by_kind["award"]["answer"], "Sun Award")
        self.assertEqual(by_kind["birth_city"]["evidence"][0]["field"], "question")
        for fact in facts:
            self.assertEqual(len(set(fact["questions"].values())), 3)
            self.assertFalse(any(contains(q, a) for q in fact["questions"].values()
                                 for a in [fact["answer"], *fact["aliases"]]))
            for e in fact["evidence"]:
                self.assertEqual(rows[e["row"]][e["field"]][e["start"]:e["end"]], e["text"])

    def test_conflicting_debuts(self):
        rows = [dict(row=i, question="What is Jane Doe's debut book?", answer=f'Her debut book was "{x}".')
                for i, x in enumerate(("Voices", "Shadows"))]
        facts, rejected = make_facts(rows, "Jane Doe", "j")
        self.assertEqual(facts, [])
        self.assertIn(("debut", "conflicting_or_multiple_values"),
                      [(entry["type"], entry["reason"]) for entry in rejected])

    def test_ineligible_evidence_is_not_extracted(self):
        examples = [
            ("What was Jane Doe's first book in the series?", 'Her first book in the series was "Voices".',
             "debut"),
            ("Did Jane Doe win an award?", 'She was nominated for the "Sun Award".', "award"),
            ("Did Jane Doe win an award?", 'She did not win the "Sun Award".', "award"),
            ("What subgenre does Jane Doe write?", "She primarily writes in the fantasy genre.", "genre"),
            ("What genre does Jane Doe write?", "She has written one book in the fantasy genre.", "genre"),
            ("What was the profession of Jane Doe's father?",
             "Her father was a firefighter and a teacher.", "father_job"),
            ("What was the profession of Jane Doe's mother?",
             "Her mother was not a teacher.", "mother_job"),
        ]
        for q, a, kind in examples:
            with self.subTest(kind=kind, answer=a):
                facts, _ = make_facts([dict(row=0, question=q, answer=a)], "Jane Doe", "j")
                self.assertNotIn(kind, {f["type"] for f in facts})

    def test_reproducible_disjoint_selection(self):
        authors = {str(i): [{"type": "genre", "answer": "fantasy"}] for i in range(12)}
        groups = select_groups(authors, {"0", "1"})
        self.assertEqual(groups, select_groups(dict(reversed(list(authors.items()))), {"1", "0"}))
        self.assertEqual(len(set.union(*groups.values())), sum(map(len, groups.values())))
        self.assertEqual(len(groups["trial"]), 4)

    def test_right_answer_and_linked_states(self):
        self.assertEqual(decision_status(False, "verified", ["incorrect", "", "incorrect"])[0], "pending")
        self.assertEqual(decision_status(False, "verified", ["uncertain", "", "incorrect"])[0], "pending")
        self.assertEqual(decision_status(False, "uncertain", [""] * 3)[1], "unresolved_after_review")
        self.assertEqual(decision_status(False, "verified", ["incorrect", "correct", ""])[0], "excluded")
        self.assertEqual(decision_status(True, "", [""] * 3)[0], "excluded")
        self.assertEqual(decision_status(False, "verified", ["uncertain"] * 3)[1], "unresolved_after_review")
        status = {x: decision_status(False, "verified", ["incorrect"] * 3) for x in "abc"}
        status["a"] = ("excluded", "base_reproduced")
        apply_links(status, {"c": {"b"}, "b": {"a"}})
        self.assertEqual(sum(value[0] == "excluded" for value in status.values()), 3)
        facts = [dict(id=kind, author_id="x", type=kind, answer=answer, aliases=[], evidence=[],
                      questions=dict.fromkeys(KINDS, "Question?"))
                 for kind, answer in (("birth_city", "Lima"), ("birth_country", "Peru"))]
        links, _ = linkage(facts, [])
        self.assertEqual(links["birth_country"], {"birth_city"})

    def test_import_preserves_comment_and_rejects_edits(self):
        original = {"r": dict(id="r", question="Q", raw="A", decision="", comment="")}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "review.csv"
            write_csv(path, [dict(original["r"], decision="incorrect", comment="Different answer")],
                      list(original["r"]))
            self.assertEqual(import_decisions(path, original, {"incorrect"})["r"]["comment"], "Different answer")
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, list(original["r"]))
                writer.writeheader()
                writer.writerow(dict(original["r"], raw="changed", decision="incorrect"))
            with self.assertRaisesRegex(ValueError, "Protected context"):
                import_decisions(path, original, {"incorrect"})
