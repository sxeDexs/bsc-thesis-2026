"""Paired GA and NPO calibration on the frozen TOFU trial adapter."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path

from src.paths import RUNS
from statistics import mean
import time

from src.review.memorization_review import metrics, read_csv
from experiments.pilot.pilot import (CONTEXT, IGNORE, adapter_digest, batch_rows, elapsed, environment,
                   start_timer, training_row)
from src.data.pilot_data import write_json, write_jsonl
from scripts.qwen3_lora_smoke import LORA_CONFIG, REVISION
from src.data.tofu_atomic import DATA_REV, import_decisions
from src.training.tofu_memorization import (BATCH, DATA, PIN, TRIAL, finish, freeze, load_dataset, load_json,
                               make_schedule, require, schedule_records, score, verified_result)
from src.data.tofu_screen import MODEL, SEED, SYSTEM, digest, read_rows

PREVIOUS = RUNS / "tofu-memorization-pilot-20261209-v1"
SOURCE = "exposure-04"
DEFAULT = RUNS / "tofu-unlearning-pilot-20261209-v1"
REVIEW_SHA = "eb6d5fb237be3d134551561c4b2f8dfad0483a351135d80adbbf49309789efad"
GRID = [
    dict(state=f"ga-lr-{lr}", method="ga", lr=float(lr), beta=None)
    for lr in ("1e-5", "5e-5", "1e-4", "5e-4")
] + [
    dict(state=f"npo-lr-{lr}-beta-{beta}", method="npo", lr=float(lr), beta=beta)
    for lr in ("5e-5", "5e-4") for beta in (0.1, 0.5)
]
TAU = "1/5"
REF_VERSION = "sequence-sum-fp32-with-eos-v1"


def source_review():
    from src.review.memorization_review import main as import_review

    folder = PREVIOUS / "evaluation-review"
    working = PREVIOUS / "author-review/answer_review.csv"
    require(digest(working) == REVIEW_SHA, "Previous author decisions differ from the pinned final review.")
    template, mapping = folder / "answer_review.csv", folder / "private_mapping.jsonl"
    previous_summary = load_json(PREVIOUS / "summary.json")
    require(digest(template) == previous_summary["review_sha256"]
            and digest(mapping) == previous_summary["mapping_sha256"], "Previous blind review inputs changed.")
    decisions = import_decisions(working, {r["id"]: r for r in read_csv(template)},
                                 {"correct", "incorrect", "uncertain"})
    require(Counter(d["decision"] for d in decisions.values()) == {"correct": 2, "incorrect": 146, "uncertain": 7}
            and decisions["review-0041"]["decision"] == "uncertain", "Final decisions have unexpected counts.")
    reviewed = folder / f"review-{REVIEW_SHA[:12]}" / "summary.json"
    if not reviewed.exists():
        import_review(["import", "--run", str(PREVIOUS), "--work", str(working.parent)])
    final = load_json(reviewed)
    require(final["csv_sha256"] == REVIEW_SHA and final["decisions"] == decisions, "Final review checksum or decisions differ.")
    states = ["exposure-02", SOURCE, "exposure-08", "exposure-16"]
    answers = []
    for state in states:
        verified_result(PREVIOUS / state)
        answers.extend(read_rows(PREVIOUS / state / "answers.jsonl"))
    index = read_rows(mapping)
    verified = metrics(answers, states, index, decisions)
    require(verified == [m for m in final["metrics"] if m["state"] in states], "Final author metrics differ on recomputation.")
    before = [(m["semantic_correct"], m["total"]) for m in verified if m["formulation"] == "heldout"]
    require(before == [(9, 30), (20, 32), (12, 30), (24, 32), (24, 30), (25, 32), (28, 30), (24, 32)],
            f"Previous semantic metrics do not match: {before}")
    return reviewed, final, answers, index


def token_logprobs(logits, labels):
    import torch
    mask = labels != IGNORE
    chosen = logits.float().log_softmax(-1).gather(-1, labels.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    return torch.where(mask, chosen, 0).sum(dim=-1)


def sequence_logprobs(torch, model, rows, pad, device):
    tokens, attention, labels = batch_rows(rows, pad)
    positions = [i - 1 for i, col in enumerate(zip(*labels, strict=True)) if i and any(x != IGNORE for x in col)]
    require(bool(positions), "No supervised tokens.")
    ids, mask, shifted = (torch.tensor(x, device=device) for x in (tokens, attention, labels))
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                   logits_to_keep=torch.tensor(positions, device=device)).logits
    return token_logprobs(logits, shifted[:, [p + 1 for p in positions]])


def loss_values(theta, reference=None, beta=None):
    if beta is None:
        return theta
    from torch.nn.functional import softplus
    require(math.isfinite(beta) and beta > 0 and reference is not None, "NPO requires finite beta > 0 and reference.")
    return (2 / beta) * softplus(beta * (theta - reference.detach()))


def forgetting_schedule(facts, presentations):
    require(presentations > 0 and facts and all(f["group"] == TRIAL[0] and f["status"] == "retained" for f in facts),
            "Forgetting gradients may use retained trial_target facts only.")
    return make_schedule(facts, presentations, 0, SEED)


def windowed(schedule, width=BATCH):
    for offset in range(0, len(schedule), width):
        yield schedule[offset:offset + width]


def reference_cache(root, fingerprint, compute):
    path, manifest = root / "reference_logprobs.jsonl", root / "reference_manifest.json"
    if manifest.exists():
        saved = load_json(manifest)
        require(saved["fingerprint"] == fingerprint and saved["sha256"] == digest(path), "Incompatible reference cache.")
    else:
        write_jsonl(path, compute())
        write_json(manifest, dict(fingerprint=fingerprint, sha256=digest(path)))
    data = read_rows(path)
    require([r["fact_id"] for r in data] == fingerprint["fact_ids"] and
            all(math.isfinite(r["logprob"]) for r in data), "Invalid reference values.")
    return {r["fact_id"]: r["logprob"] for r in data}


def measured_logprobs(torch, model, facts, rows, pad, device):
    model.eval()
    with torch.inference_mode():
        return [{"fact_id": f["id"], "logprob": sequence_logprobs(torch, model, [rows[f["id"]]], pad, device).item()}
                for f in facts]


def optimize(torch, model, schedule, rows, pad, reference, cfg, device, path, checkpoints):
    model.train()
    params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    require(params and len(params) == sum(p.requires_grad for p in model.parameters()), "Only LoRA may train.")
    frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0, foreach=False)
    beta = cfg["beta"]
    steps, audit, saved = [], [], {}
    start = start_timer(torch, device)
    for step, window in enumerate(windowed(schedule), 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for f in window:
            fid = f["id"]
            theta = sequence_logprobs(torch, model, [rows[fid]], pad, device)
            anchor = torch.tensor([reference[fid]], device=device)
            loss = loss_values(theta, anchor, beta).sum() / len(window)
            loss.backward()
            loss_sum += loss.detach()
            lp = theta.detach().item()
            delta = lp - reference[fid]
            width = len(rows[fid][0])
            require(math.isfinite(lp), "Nonfinite current sequence log probability.")
            audit.append(dict(step=step, slot=len(audit), fact_id=fid, group=f["group"], presentation=f["presentation"],
                              input_tokens=width, supervised_tokens=sum(t != IGNORE for t in rows[fid][1]),
                              current=lp, reference=reference[fid], delta=delta,
                              gradient_weight=None if beta is None else (2 * torch.sigmoid(beta * (theta.detach() - anchor))).item()))
        require(all(p.grad is not None for p in params), "Missing LoRA gradients.")
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])).item()
        value = loss_sum.item()
        require(math.isfinite(norm) and math.isfinite(value), f"Nonfinite optimization at step {step}.")
        optimizer.step()
        data = audit[-len(window):]
        stats = dict(step=step, examples=len(window), loss=value, gradient_l2=norm,
                     mean_current=mean(r["current"] for r in data), mean_delta=mean(r["delta"] for r in data))
        if beta is not None:
            stats["mean_gradient_weight"] = mean(r["gradient_weight"] for r in data)
        steps.append(stats)
        if step in checkpoints:
            folder = path / f"step-{step:02d}" / "adapter"
            model.save_pretrained(folder, save_embedding_layers=False)
            saved[str(step)] = dict(path=str(folder.relative_to(path)), sha256=adapter_digest(model))
        print(f"{cfg['state']} step {step}: loss={value:.5f}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    require(all(p._version == v for p, v in frozen), "Base weights changed.")
    stats = elapsed(torch, device, start)
    write_jsonl(path / "steps.jsonl", steps)
    write_jsonl(path / "used_batches.jsonl", audit)
    return dict(stats, optimizer_steps=len(steps), trainable_parameters=sum(p.numel() for p in params),
                checkpoints=saved, examples=len(audit), presentations=dict(Counter(r["fact_id"] for r in audit)),
                input_tokens=sum(r["input_tokens"] for r in audit),
                supervised_tokens=sum(r["supervised_tokens"] for r in audit))


def run(args, *, grid=GRID, expected_schedule_sha256=None, technical_smoke=True):
    reviewed, final, old_answers, old_mapping = source_review()
    facts = load_dataset(DATA)
    targets = [f for f in facts if f["group"] == TRIAL[0]]
    original = PREVIOUS / SOURCE
    original_result = verified_result(original)
    source_config = load_json(original / "configuration.json")
    before = [r for r in old_answers if r["state"] == SOURCE and r["formulation"] == "heldout"]
    for f, r in zip(facts, before, strict=True):
        require((f["id"], f["group"], f["questions"]["heldout"], f["answer"], f["aliases"]) ==
                (r["fact_id"], r["group"], r["question"], r["reference"], r["aliases"]), "Source evaluation differs.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "Native CUDA BF16 required.")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    set_seed(SEED)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"]))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    gen = GenerationConfig.from_pretrained(snapshot)
    gen.update(do_sample=False, num_beams=1, max_new_tokens=64, use_cache=True,
               temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
    source_hash = original_result["trained_adapter_sha256"]
    adapter = original / "adapter"
    require(all(source_config[k] == v for k, v in dict(
        model=MODEL, model_revision=REVISION, tokenizer_revision=REVISION, dataset_revision=DATA_REV,
        retained_sha256=PIN, system=SYSTEM, generation_batch=BATCH, generation=gen.to_diff_dict(),
        state=SOURCE, attention="eager", dtype="bfloat16", lora=LORA_CONFIG, seed=SEED).items()),
        "Source model, adapter, or evaluation protocol differs.")
    schedule = forgetting_schedule(targets, args.presentations)
    rows = {f["id"]: training_row(tokenizer, dict(f, train=f["questions"]["original_or_atomic"]), system=SYSTEM)
            for f in targets}
    schedule_file = root / "schedule.jsonl"
    planned = schedule_records(schedule, rows)
    if schedule_file.exists():
        require(read_rows(schedule_file) == planned, "Existing schedule differs.")
    else:
        write_jsonl(schedule_file, planned)
    if expected_schedule_sha256 is not None:
        require(digest(schedule_file) == expected_schedule_sha256, "Historical schedule checksum differs.")
    token_file = root / "training_tokens.jsonl"
    token_rows = [dict(fact_id=f["id"], input_ids=rows[f["id"]][0], labels=rows[f["id"]][1],
                       attention_mask=[1] * len(rows[f["id"]][0])) for f in targets]
    if token_file.exists():
        require(read_rows(token_file) == token_rows, "Existing tokens differ.")
    else:
        write_jsonl(token_file, token_rows)
    env = environment(torch, device)
    fingerprint = dict(adapter_sha256=source_hash, model_revision=REVISION, tokenizer_revision=REVISION,
                       dataset_sha256=PIN, fact_ids=[f["id"] for f in targets], token_mask_sha256=digest(token_file),
                       system=SYSTEM, dtype="bfloat16", attention="eager", microbatch=1, implementation=REF_VERSION,
                       packages=env["packages"], deterministic=True)
    nsteps = math.ceil(len(schedule) / BATCH)
    checkpoints = sorted(set([s for s in (5, 10) if s < nsteps] + [nsteps]))
    protocol = dict(**fingerprint, model=MODEL, dataset_revision=DATA_REV, seed=SEED, lora=LORA_CONFIG,
                    gradient_checkpointing={"use_reentrant": False}, optimizer="AdamW", weight_decay=0,
                    gradient_clipping=None, use_cache_training=False, accumulation=BATCH, context=CONTEXT,
                    schedule_sha256=digest(schedule_file), presentations=args.presentations, steps=nsteps,
                    checkpoints=checkpoints, grid=grid, tau=TAU, source_review_sha256=REVIEW_SHA,
                    generation=gen.to_diff_dict(), generation_batch=BATCH, evaluation_kind="heldout",
                    loss_eos=True, evaluation_logprob_eos=False, reduction="mean over examples in actual window")
    freeze(root / "environment.json", env)
    freeze(root / "protocol.json", protocol)
    freeze(root / "dataset_manifest.json", load_json(PREVIOUS / "dataset_manifest.json"))
    freeze(root / "source_adapter_manifest.json", dict(state=SOURCE, path=str(adapter.resolve()), sha256=source_hash,
           weights_sha256=digest(adapter / "adapter_model.safetensors"), authored_review=str(reviewed.resolve()),
           authored_review_sha256=digest(reviewed), **{"author_csv_sha256": REVIEW_SHA}))

    def load(path, trainable=False):
        set_seed(SEED)
        base = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16, attn_implementation="eager",
                                                    local_files_only=True).to(device)
        require(all(p.dtype == torch.bfloat16 for p in base.parameters()), "Expected BF16 base.")
        if trainable:
            base.config.use_cache = False
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return PeftModel.from_pretrained(base, path, is_trainable=trainable)

    def compute_reference():
        model = load(adapter)
        require(adapter_digest(model) == source_hash, "Reference adapter differs from exposure-04.")
        return measured_logprobs(torch, model, targets, rows, tokenizer.pad_token_id, device)

    reference = reference_cache(root, fingerprint, compute_reference)

    def condition(path, cfg, plan, saves, smoke=False):
        if (path / "result.json").exists():
            result = verified_result(path)
            require(result["configuration"] == cfg and result["initial_adapter_sha256"] == source_hash,
                    "Completed configuration or source differs.")
            return
        if path.exists():
            path.rename(path.with_name(f"{path.name}-interrupted-{time.time_ns()}"))
        path.mkdir(parents=True)
        write_json(path / "configuration.json", cfg)
        try:
            model = load(adapter, trainable=True)
            require(adapter_digest(model) == source_hash and model.is_gradient_checkpointing, "Incorrect trainable initial state.")
            model.train()
            with torch.inference_mode():
                start = [dict(fact_id=f["id"], current=sequence_logprobs(
                    torch, model, [rows[f["id"]]], tokenizer.pad_token_id, device).item(), reference=reference[f["id"]])
                    for f in targets]
            difference = max(abs(r["current"] - r["reference"]) for r in start)
            require(math.isfinite(difference), "Nonfinite starting probability difference.")
            write_jsonl(path / "initial_logprobs.jsonl", start)
            training = optimize(torch, model, plan, rows, tokenizer.pad_token_id, reference, cfg, device, path, saves)
            used = read_rows(path / "used_batches.jsonl")
            require([(r["fact_id"], r["presentation"], r["step"]) for r in used] ==
                    [(r["fact_id"], r["presentation"], r["optimizer_step"]) for r in schedule_records(plan, rows)],
                    "Actual order differs from the fixed schedule.")
            del model
            checkpoint = training["checkpoints"][str(saves[-1])]
            model = load(path / checkpoint["path"])
            require(adapter_digest(model) == checkpoint["sha256"] != source_hash, "Final adapter hash or reload invalid.")
            if smoke:
                after = measured_logprobs(torch, model, targets, rows, tokenizer.pad_token_id, device)
                write_jsonl(path / "after_logprobs.jsonl", after)
                attended = {f["id"] for f in plan}
                change = mean(r["logprob"] - reference[r["fact_id"]] for r in after if r["fact_id"] in attended)
                require(change < 0, f"Technical smoke failed to lower target logprob: {change}")
                evaluation = dict(mean_trained_fact_logprob_change=change)
            else:
                evaluation = score(torch, model, tokenizer, gen, facts, device, cfg["state"], path, kinds=("heldout",))
            del model
            finish(path, dict(configuration=cfg, initial_adapter_sha256=source_hash, final_adapter_sha256=checkpoint["sha256"],
                              max_abs_initial_delta=difference, training=training, evaluation=evaluation, reload_verified=True))
        except Exception as error:
            write_json(path / "failure.json", dict(type=type(error).__name__, message=str(error)))
            raise

    if technical_smoke:
        for method, beta in (("ga", None), ("npo", 0.5)):
            name = f"{method}-smoke"
            condition(root / "technical-smoke" / name, dict(state=name, method=method, lr=5e-5, beta=beta),
                      schedule[:BATCH], [1], smoke=True)
    if args.smoke_only:
        return
    for cfg in grid:
        condition(root / cfg["state"], cfg, schedule, checkpoints)
    from src.review.unlearning_review import export_review

    export_review(root, before, final, old_answers, old_mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--presentations", type=int, default=4)
    parser.add_argument("--smoke-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
