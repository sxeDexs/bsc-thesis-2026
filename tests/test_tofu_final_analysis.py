from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import stdev
import unittest

from src.analysis.tofu_final_analysis import (DATA, ROOT, Inputs, analyze, comparable, load, overlap,
                                 normalized, transitions, unique, verify_primary)


class FinalAnalysisTests(unittest.TestCase):
    def test_transitions_and_undefined_ratios(self):
        pairs=[(1,1),(1,0),(1,0),(0,1),(0,0)]
        r=transitions(pairs)
        self.assertEqual((r["cc"],r["ci"],r["ic"],r["ii"]),(1,2,1,1))
        self.assertAlmostEqual(r["before"]-r["after"],r["delta"])
        self.assertAlmostEqual(r["lost"],2/3)
        self.assertIsNone(transitions([(0,1)])["lost"])
        self.assertIsNone(transitions([(1,1)])["gained"])

    def test_overlap_and_pair_tie(self):
        self.assertIsNone(overlap(set(),set())["jaccard"])
        self.assertTrue(overlap(set(),set())["both_empty"])
        self.assertEqual(overlap({1,2},{2,3})["jaccard"],1/3)
        a=(5,Fraction(1,5),0); b=(10,Fraction(1,4),0)
        self.assertEqual(comparable([a,b],[a,b]),(b,b))
        self.assertIsNone(comparable([a],[(5,Fraction(19,100),0)]))

    def test_key_integrity_and_full_normalization(self):
        with self.assertRaises(ValueError):
            unique([{"id":"A"},{"id":"A"}],lambda r:r["id"])
        self.assertEqual(normalized("  A   B?!  "),"a b")
        self.assertNotEqual(normalized("Not A."),normalized("A."))

    def test_full_series_and_repeatability(self):
        main,data=(ROOT,DATA) if ROOT.exists() else (Path("inputs/main"),Path("inputs/data"))
        facts,obs,plans,*_,saved=load(Inputs(main,data))
        tables=analyze(facts,obs,plans)
        verify_primary(tables,saved)
        self.assertEqual(Counter(r["decision"] for r in obs.values())["uncertain"],
                         sum(r["decision"]=="uncertain" and not r["ok"] for r in obs.values()))
        self.assertEqual(tables,analyze(facts,obs,plans))
        rows=[r for r in tables["primary_per_seed"] if (r["method"],r["exposure"],r["formulation"],r["step"])==
              ("ga",2,"heldout",10)]
        a=next(r for r in tables["primary_results"] if (r["method"],r["exposure"],r["formulation"],r["step"])==
              ("ga",2,"heldout",10))
        self.assertAlmostEqual(a["selectivity_sd"],stdev(r["target_delta"]-r["control_delta"] for r in rows))
        pair=next(r for r in tables["paired_differences"] if (r["seed"],r["exposure"],r["formulation"],r["step"])==
                  (rows[0]["seed"],2,"heldout",10))
        npo=next(r for r in tables["primary_per_seed"] if (r["seed"],r["exposure"],r["formulation"],r["step"],r["method"])==
                 (rows[0]["seed"],2,"heldout",10,"npo"))
        self.assertAlmostEqual(pair["target_delta"],rows[0]["target_delta"]-npo["target_delta"])
