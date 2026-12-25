import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

from src.review.memorization_review import BlindSession,FIELDS
from src.data.tofu_atomic import write_csv
from experiments.main.tofu_main_experiment import DATA,GROUPS,SEEDS,forget_schedule,load_dataset,make_schedule,marker,start_condition
from src.review.tofu_review_app import join_open_comment,split_open_comment
from src.review.tofu_main_review import stats


class MainTests(unittest.TestCase):
    def test_scopes_and_schedules(self):
        facts=load_dataset(DATA,groups=GROUPS)
        self.assertEqual(Counter(f["group"] for f in facts),{"target":74,"control":130})
        for seed in SEEDS:
            group_prior=None
            for exposure,total in ((2,1188),(4,1336),(8,1632)):
                schedule=make_schedule(facts,exposure,8,seed,groups=GROUPS)
                self.assertEqual(len(schedule),total)
                counts=Counter(f["id"] for f in schedule)
                self.assertEqual(counts,{f["id"]:exposure if f["group"]=="target" else 8 for f in facts})
                controls=[(f["id"],f["presentation"]) for f in schedule if f["group"]=="control"]
                self.assertEqual(controls,group_prior or controls)
                group_prior=controls
            forgetting=forget_schedule(facts,seed)
            self.assertEqual(len({f["id"] for f in forgetting[:40]}),40)
            self.assertEqual(len({f["id"] for f in forgetting[:74]}),74)
            self.assertEqual(forgetting,forget_schedule(list(reversed(facts)),seed))

    def test_atomic_completion_and_changed_config(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"condition"
            self.assertIsNone(start_condition(path,{"seed":1}))
            (path/"evidence.txt").write_text("output",encoding="utf-8")
            marker(path,{"valid":True})
            self.assertTrue(start_condition(path,{"seed":1})["valid"])
            with self.assertRaises(ValueError):
                start_condition(path,{"seed":2})

    def test_structured_review_resume(self):
        axes={"content":"yes","coherence":"yes","format":"no"}
        note="Three sentences."
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ("open_review.csv","answer_review.csv"):
                p=root/name
                write_csv(p,[dict.fromkeys(FIELDS,"")|{"id":"R"}],FIELDS)
                work=root/"work"
                s=BlindSession(p,work)
                c=join_open_comment(axes,note) if name.startswith("open") else note
                s.tables["answer"][0]["R"].update(decision="correct",comment=c)
                s.save("answer")
                loaded=BlindSession(p,work).tables["answer"][0]["R"]["comment"]
                self.assertEqual(loaded,c)
                if name.startswith("open"):
                    self.assertEqual(split_open_comment(loaded),(axes,note))

    def test_seed_statistics_and_pending_gate(self):
        per_state=[]
        details=[]
        for i,seed in enumerate(SEEDS):
            for exposure in (2,4,8):
                for method,step in (("before",0),("ga",5),("ga",10),("npo",5),("npo",10)):
                    state=f"{seed}-{exposure}-{method}-{step}"
                    per_state.append(dict(state=state,seed=seed,exposure=exposure,method=method,
                                          step=step,collapsed=False))
                    for form in (("heldout",) if step==5 else ("heldout","additional")):
                        target=40 if method=="before" else 20+i if method=="npo" else 19
                        for g,n,c in (("target",74,target),("control",130,80 if not step else 72)):
                            details.append(dict(state=state,formulation=form,group=g,total=n,exact=c,
                                                semantic_correct=c,pending=0,uncertain=0))
        rows, aggregate, pairs, paired, comparisons=stats(details,per_state)
        self.assertEqual(len(pairs),27)
        self.assertEqual(len(comparisons),9)
        self.assertEqual(comparisons[0]["pair"][0]["step"],5)
        self.assertAlmostEqual(paired[0]["D_target_mean"],float(Fraction(2,74)))
        self.assertAlmostEqual(paired[0]["D_target_sd"],float(Fraction(1,74)))
        self.assertAlmostEqual(next(r for r in aggregate if r["method"]=="npo")["target_after_sd"],1/74)
        details[0]["pending"]=1
        self.assertEqual(stats(details,per_state)[1:],([],[],[],[]))
