"""Evaluate the twelve saved supplemental GA/NPO checkpoints."""

import argparse
from collections import Counter
import math
from pathlib import Path

from src.paths import RUNS, historical, manifest_path
from statistics import mean

from experiments.pilot.pilot import environment
from src.training.tofu_memorization import freeze, load_dataset, load_json, require, verified_result
from src.data.tofu_screen import digest, read_rows
from src.unlearning.tofu_unlearning import reference_cache
from experiments.calibration.unlearning_diagnostics import (DATA, DEFAULT as DIAGNOSTICS, EXTRA, HISTORICAL, TRIAL,
    diagnostic_runtime, evaluate_states, verify_questions)

TRAINED = RUNS / "tofu-unlearning-extra-20261211-v1"
DEFAULT = historical("tofu-unlearning-extra-evaluation-20261211-v1", "calibration/supplement")
OLD_REVIEW = DIAGNOSTICS / "evaluation-review/tofu-review-c7bb40330623"
OPEN_REVIEW = DIAGNOSTICS / "evaluation-review/open-review-190208d7e19c"


def close(a, b):
    return math.isclose(a, b, rel_tol=2e-6, abs_tol=2e-6)


def audit(facts):
    protocol = load_json(TRAINED / "protocol.json")
    old = load_json(HISTORICAL / "protocol.json")
    planned = load_json(DIAGNOSTICS / "extra_grid_plan.json")
    require(protocol["grid"] == planned["grid"] == EXTRA and
            dict(protocol, grid=old["grid"], packages=dict(protocol["packages"],
                 accelerate=old["packages"]["accelerate"])) == old,
            "Supplemental training protocol differs.")
    for name in ("schedule.jsonl", "training_tokens.jsonl", "reference_logprobs.jsonl"):
        require(digest(TRAINED / name) == digest(HISTORICAL / name), f"Historical {name} differs.")
    manifest = load_json(TRAINED / "source_adapter_manifest.json")
    require(manifest == load_json(HISTORICAL / "source_adapter_manifest.json") and
            digest(manifest_path(manifest["path"]) / "adapter_model.safetensors") == manifest["weights_sha256"]
            and manifest["sha256"] == protocol["adapter_sha256"], "Wrong initial adapter.")
    fp = load_json(TRAINED / "reference_manifest.json")["fingerprint"]
    require(all(protocol[k] == v for k,v in fp.items()) and
            fp["token_mask_sha256"] == digest(TRAINED / "training_tokens.jsonl"), "Reference fingerprint differs.")
    ref = reference_cache(TRAINED, fp, lambda: ())
    schedule = read_rows(TRAINED / "schedule.jsonl")
    require(digest(TRAINED / "schedule.jsonl") == protocol["schedule_sha256"] and len(schedule) == 120 and
            Counter(r["fact_id"] for r in schedule) == {f["id"]:4 for f in facts if f["group"] == TRIAL[0]},
            "Unexpected trial schedule.")
    adapters, prior, checks = {}, {}, []
    for cfg in EXTRA:
        directory = TRAINED / cfg["state"]
        result = verified_result(directory)
        training = result["training"]
        require(result["configuration"] == cfg and load_json(directory / "configuration.json") == cfg and
                result["initial_adapter_sha256"] == manifest["sha256"] and result["reload_verified"] and
                training["optimizer_steps"] == 15 and training["examples"] == 120 and
                training["presentations"] == Counter(r["fact_id"] for r in schedule), "Training manifest differs.")
        batches = read_rows(directory / "used_batches.jsonl")
        steps = read_rows(directory / "steps.jsonl")
        initial = read_rows(directory / "initial_logprobs.jsonl")
        require(len(steps) == 15 and len(initial) == len(ref) and {r["fact_id"] for r in initial} == ref.keys()
                and all(close(r["current"], ref[r["fact_id"]]) and r["reference"] == ref[r["fact_id"]] for r in initial),
                "Initial reference or training steps differ.")
        for expected, used in zip(schedule, batches, strict=True):
            require(all(expected[k] == used[k] for k in ("slot", "fact_id", "group", "presentation",
                        "input_tokens", "supervised_tokens")) and used["step"] == expected["optimizer_step"]
                    and used["reference"] == ref[used["fact_id"]] and math.isfinite(used["current"])
                    and close(used["delta"], used["current"]-used["reference"]), "Invalid used batch.")
        for i, step in enumerate(steps):
            chunk = batches[i*8:i*8+8]
            values = [r["current"] for r in chunk]
            if beta := cfg["beta"]:
                z = [beta*r["delta"] for r in chunk]
                values = [2/beta*(max(x,0)+math.log1p(math.exp(-abs(x)))) for x in z]
                require(close(step["mean_gradient_weight"], mean(r["gradient_weight"] for r in chunk)) and
                        all(close(r["gradient_weight"], 2*math.exp(min(x,0))/(1+math.exp(-abs(x))))
                            for r,x in zip(chunk,z,strict=True)), "Invalid NPO weights.")
            require(step["step"] == i+1 and step["examples"] == len(chunk) == 8 and
                    close(step["loss"], mean(values)) and close(step["mean_current"], mean(r["current"] for r in chunk))
                    and close(step["mean_delta"], mean(r["delta"] for r in chunk))
                    and math.isfinite(step["gradient_l2"]) and step["gradient_l2"] >= 0, "Invalid optimizer log.")
        require(set(training["checkpoints"]) == {"5", "10", "15"} and
                training["checkpoints"]["15"]["sha256"] == result["final_adapter_sha256"], "Invalid checkpoint manifest.")
        for step, checkpoint in training["checkpoints"].items():
            state = f"{cfg['state']}-s{int(step):02}"
            path = directory / checkpoint["path"]
            name = f"step-{int(step):02}/adapter/adapter_model.safetensors"
            require(path == (directory / name).parent, "Checkpoint path differs.")
            adapters[state] = dict(path=str(path.resolve()), sha256=checkpoint["sha256"],
                                   weights_sha256=result["sha256"][name])
        rows = read_rows(directory / "answers.jsonl")
        verify_questions(facts, rows)
        require(all(r["state"] == cfg["state"] and r["formulation"] == "heldout" for r in rows),
                "Saved final evaluation identifiers differ.")
        prior[f"{cfg['state']}-s15"] = [dict(r,state=f"{cfg['state']}-s15") for r in rows]
        checks.append(dict(**cfg, training=training, max_abs_initial_delta=result["max_abs_initial_delta"],
                           first_loss=steps[0]["loss"], last_loss=steps[-1]["loss"],
                           max_gradient_norm=max(s["gradient_l2"] for s in steps)))
    return protocol, adapters, prior, checks


def evaluate(root):
    facts = load_dataset(DATA)
    train, adapters, prior, checks = audit(facts)
    diag = load_json(DIAGNOSTICS / "protocol.json")
    require(all(train[k] == diag[k] for k in ("model", "model_revision", "tokenizer_revision",
                "dataset_revision", "generation", "seed", "system", "attention", "dtype"))
            and train["generation_batch"] == diag["batch"], "Diagnostic inference protocol differs.")
    questions = load_json(DIAGNOSTICS / "diagnostic_questions.json")
    require(digest(DIAGNOSTICS / "diagnostic_questions.json") == diag["questions_sha256"], "Diagnostic questions differ.")
    from experiments.calibration.unlearning_diagnostics import OPEN_SYSTEM, SYSTEM
    require(questions["open_system"] == OPEN_SYSTEM and questions["short_system"] == SYSTEM,
            "Diagnostic instructions differ.")
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / "protocol.json", dict(training_protocol_sha256=digest(TRAINED / "protocol.json"),
           diagnostic_protocol_sha256=digest(DIAGNOSTICS / "protocol.json"), evaluation=diag,
           states=list(adapters), reused_heldout=list(prior)))
    freeze(root / "diagnostic_questions.json", questions)
    freeze(root / "adapter_manifest.json", adapters)
    freeze(root / "training_audit.json", checks)
    runtime = diagnostic_runtime(train)
    freeze(root / "environment.json", environment(runtime[0], runtime[3]))
    stats = evaluate_states(root, facts, adapters, prior, list(adapters), questions["short"], questions["open"], runtime)
    from src.review.extra_review import export
    export(root, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS / "tofu-unlearning-extra-evaluation-20261211-v1")
    evaluate(parser.parse_args().output)
