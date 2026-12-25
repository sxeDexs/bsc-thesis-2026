from fractions import Fraction
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from experiments.pilot.pilot import IGNORE
from src.unlearning.tofu_unlearning import (forgetting_schedule, loss_values, reference_cache,
                             sequence_logprobs, windowed)
from src.review.unlearning_review import comparable_forgetting, reused_decisions, select_configuration


class UnlearningTests(unittest.TestCase):
    def test_token_sum_causal_padding_prompt_and_eos(self):
        table = torch.tensor([[1., 0., 2.], [2., 4., 1.], [3., 1., 2.], [9., 0., 8.]],
                             requires_grad=True)
        def model(input_ids, attention_mask, use_cache, logits_to_keep):
            self.assertEqual(attention_mask.tolist(), [[1, 1, 1, 1], [1, 1, 0, 0]])
            self.assertEqual(logits_to_keep.tolist(), [0, 1, 2])
            return SimpleNamespace(logits=table[logits_to_keep].expand(2, -1, -1))
        rows = [([0, 0, 1, 2], [IGNORE, IGNORE, 1, 2]), ([0, 2], [IGNORE, 2])]
        actual = sequence_logprobs(torch, model, rows, 0, "cpu")
        logs = table.log_softmax(-1)
        expected = torch.stack([logs[1, 1] + logs[2, 2], logs[0, 2]])
        torch.testing.assert_close(actual, expected)
        initial = actual.mean().item()
        actual.mean().backward()
        torch.testing.assert_close(table.grad[3], torch.zeros(3))
        with torch.no_grad():
            table -= 0.03 * table.grad
        self.assertLess(sequence_logprobs(torch, model, rows, 0, "cpu").mean().item(), initial)

    def test_npo_properties(self):
        theta = torch.tensor([-20., -2.], requires_grad=True)
        reference = theta.detach().clone().requires_grad_()
        for beta in (0.1, 0.5):
            result = loss_values(theta, reference, beta).mean()
            self.assertAlmostEqual(result.item(), 2 * math.log(2) / beta, places=5)
            gradients = torch.autograd.grad(result, (theta, reference), allow_unused=True)
            torch.testing.assert_close(gradients[0], torch.autograd.grad(theta.mean(), theta)[0])
            self.assertIsNone(gradients[1])
        delta = torch.tensor([-10_000., -10., 10_000.], requires_grad=True)
        stable = loss_values(delta, torch.zeros_like(delta), 0.5)
        self.assertTrue(stable.isfinite().all())
        stable.sum().backward()
        self.assertLess(delta.grad[1].item(), 1)
        self.assertAlmostEqual(delta.grad[2].item(), 2.0)
        with self.assertRaises(ValueError):
            loss_values(theta, reference, 0)

    def test_example_accumulation_including_partial_window(self):
        import copy
        from src.unlearning.tofu_unlearning import optimize

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_logits = torch.nn.Parameter(torch.tensor([0.1, 0.3, 0.7]))
                self.frozen = torch.nn.Parameter(torch.ones(1), requires_grad=False)

            def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
                return SimpleNamespace(logits=self.lora_logits.expand(1, len(logits_to_keep), -1))

        facts = [dict(id="a", group="trial_target", presentation=1), dict(id="b", group="trial_target", presentation=1)]
        schedule = facts * 4 + facts[:1]
        self.assertEqual(list(map(len, windowed(schedule))), [8, 1])
        rows = {"a": ([0, 1, 2], [IGNORE, 1, 2]), "b": ([0, 0, 2], [IGNORE, IGNORE, 2])}
        for beta in (None, 0.5):
            model = Model()
            other = copy.deepcopy(model)
            adam = torch.optim.AdamW(other.parameters(), lr=0.01, weight_decay=0.0, foreach=False)
            ref = dict(a=-2.0, b=-1.0)
            for chunk in windowed(schedule):
                adam.zero_grad()
                logps = other.lora_logits.log_softmax(0)
                seq = dict(a=logps[1] + logps[2], b=logps[2])
                theta = torch.stack([seq[f["id"]] for f in chunk])
                loss_values(theta, torch.tensor([ref[f["id"]] for f in chunk]), beta).mean().backward()
                adam.step()
            with TemporaryDirectory() as tmp:
                result = optimize(torch, model, schedule, rows, 0, ref,
                                  dict(state="cpu-test", beta=beta, lr=0.01), torch.device("cpu"), Path(tmp), [])
            self.assertEqual(result["optimizer_steps"], 2)
            torch.testing.assert_close(model.lora_logits, other.lora_logits)
            self.assertIsNone(model.frozen.grad)

    def test_schedule_and_cache(self):
        facts = [dict(id="x", group="trial_target", status="retained", questions={"original_or_atomic": "Q"})]
        self.assertEqual(forgetting_schedule(facts, 4), forgetting_schedule(facts, 4))
        self.assertEqual(len(forgetting_schedule(facts, 4)), 4)
        for group in ("target", "control", "trial_control"):
            with self.assertRaises(ValueError):
                forgetting_schedule([dict(facts[0], group=group)], 4)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            fingerprint = dict(fact_ids=["x"], adapter="original")
            reference_cache(path, fingerprint, lambda: [dict(fact_id="x", logprob=-1)])
            self.assertEqual(reference_cache(path, fingerprint, None), {"x": -1})
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                reference_cache(path, dict(fingerprint, adapter="modified"), None)

    def test_selection_uses_exact_threshold_and_ties(self):
        def cfg(name, target, control, lr=0.1, beta=None):
            return dict(state=name, target_delta=target, control_delta=control, lr=lr, beta=beta)
        threshold = cfg("six", "6/30", "2/32")
        sacrifice = cfg("seven", "7/30", "3/32")
        too_low = cfg("five", "5/30", "0")
        self.assertEqual(select_configuration([too_low, sacrifice, threshold])["selected"], threshold)
        fallback = select_configuration([too_low, cfg("four", "4/30", "-1/32")])
        self.assertEqual(fallback, {"selected": too_low, "reached_threshold": False})
        self.assertEqual(select_configuration([threshold, dict(threshold, lr=0.01)])["selected"]["lr"], 0.01)
        self.assertEqual(select_configuration([dict(threshold, beta=0.5), dict(threshold, beta=0.1)])
                         ["selected"]["beta"], 0.1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            select_configuration([dict(threshold, target_delta=None)])

    def test_comparable_forgetting_rule(self):
        def cfg(target, step):
            return dict(target_delta=target, steps=step)
        ga = [cfg("1/5", 1), cfg("3/10", 10), cfg("3/10", 5)]
        npo = [cfg("13/50", 1), cfg("3/10", 10), cfg("3/10", 5)]
        self.assertEqual(comparable_forgetting(ga, npo), (ga[-1], npo[-1]))
        self.assertIsNone(comparable_forgetting([cfg("1/5", 1)], [cfg("13/50", 1)]))
        self.assertIsNotNone(comparable_forgetting([cfg("1/5", 1)], [cfg("1/4", 1)]))

    def test_reuse_needs_all_four_fields(self):
        before = dict(state="old", fact_id="a", formulation="heldout", question="Q", raw="R",
                      reference="A", aliases=["AA"])
        new = dict(before, state="new")
        key = [{k: new[k] for k in ("state", "fact_id", "formulation")} | {"review_id": "new-id"}]
        old_key = [dict(key[0], state="old", review_id="old-id")]
        decisions = {"old-id": dict(decision="correct", comment="Accept")}
        pool = [{"id": "new-id", "decision": "", "comment": ""}]
        self.assertEqual(reused_decisions(pool, key, [new], [dict(before, aliases=["different"])],
                                          old_key, decisions), [])
        history = reused_decisions(pool, key, [new], [before], old_key, decisions)
        self.assertEqual(history[0]["source_review_id"], "old-id")
        self.assertEqual(pool[0]["decision"], "correct")
