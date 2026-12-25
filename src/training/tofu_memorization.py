"""Controlled LoRA exposure pilot on the finalized TOFU trial authors."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from src.paths import ATOMIC, REVIEW, historical
import time

from experiments.pilot.pilot import (CONTEXT, IGNORE, LR, adapter_digest, batch_rows, chat, check_tokenization,
                   elapsed, encode, environment, evaluate, start_timer, train, training_row)
from src.data.pilot_data import correct, normalize, write_json, write_jsonl
from scripts.qwen3_lora_smoke import LORA_CONFIG, REVISION
from src.data.tofu_atomic import DATA_REV
from src.data.tofu_screen import KINDS, MODEL, SEED, SYSTEM, digest, is_refusal, read_rows

DATA = historical(ATOMIC, "atomic") / REVIEW
PIN = "b80ca97bb6e6d666fe224303b96f1d6103780648b0fc7f2b775ae2c51e17aa3f"
COUNTS = dict(target=74, control=130, trial_target=30, trial_control=32)
TRIAL = ("trial_target", "trial_control")
EVAL = ("heldout", "additional")
BATCH = 8


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_dataset(root, expected=COUNTS, pinned=PIN, *, groups=TRIAL):
    summary = load_json(root / "summary.json")
    require(summary["complete"] is True, "Author review is incomplete.")
    names = ("retained_facts.jsonl", "excluded_facts.jsonl", "pending_facts.jsonl")
    for name in names:
        require(digest(root / name) == summary["sha256"][name], f"Checksum mismatch: {name}")
    require(digest(root / names[0]) == pinned, "Retained data differs from the pinned selection.")
    facts, excluded, pending = (read_rows(root / name) for name in names)
    require(not pending and all(not g["pending"] for g in summary["groups"]), "Pending facts are present.")
    require(all({"id", "author_id", "author", "type", "answer", "aliases", "questions", "group",
                 "status", "reason"} <= f.keys() for f in facts), "A required fact field is missing.")
    ids = {f["id"] for f in facts}
    rejected_ids = {f["id"] for f in excluded}
    require(len(ids) == len(facts) and len(rejected_ids) == len(excluded) and not ids & rejected_ids,
            "Duplicate fact IDs or overlap with excluded facts.")
    require(Counter(f["group"] for f in facts) == Counter(expected), "Unexpected finalized group counts.")
    require(all(f["status"] == "retained" and f["answer"].strip() and "\n" not in f["answer"]
                and set(f["questions"]) == set(KINDS) for f in facts), "Invalid retained fact or questions.")
    authors = {(f["author_id"], f["group"]) for f in facts}
    require(len(authors) == len({a for a, _ in authors}), "Author groups overlap.")
    names_by_group = {(normalize(f["author"]), f["group"]) for f in facts}
    require(len(names_by_group) == len({a for a, _ in names_by_group}), "Author names overlap across groups.")
    questions = [normalize(q) for f in facts for q in f["questions"].values()]
    require(all(questions) and len(set(questions)) == len(questions), "Question leakage or duplicates.")
    return [f for f in facts if f["group"] in groups]


def make_schedule(facts, target, control, seed, *, groups=TRIAL):
    require(all(f["group"] in groups and f["status"] == "retained" for f in facts),
            "Non-trial or pending fact." if groups == TRIAL else "Unexpected group or pending fact.")
    schedule = [dict(f, train=f["questions"]["original_or_atomic"], presentation=n)
                for f in facts for n in range(1, (target if f["group"] == groups[0] else control) + 1)]
    return sorted(schedule, key=lambda f: sha256(f"{seed}:{f['id']}:{f['presentation']}".encode()).digest())


def freeze(path, value):
    if path.exists():
        require(load_json(path) == value, f"Resume configuration differs: {path}")
    else:
        write_json(path, value)


def verified_result(path):
    result = load_json(path / "result.json")
    for name, value in result["sha256"].items():
        require(digest(path / name) == value, f"Completed condition checksum mismatch: {path / name}")
    return result


def finish(path, result):
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.name != "result.json")
    write_json(path / "result.json", dict(result, sha256={p.relative_to(path).as_posix(): digest(p) for p in files}))


def probabilities(torch, model, tokenizer, facts, device):
    model.eval()
    rows = [training_row(tokenizer, dict(f, train=f["heldout"]), system=SYSTEM) for f in facts]
    result = []
    with torch.inference_mode():
        for offset in range(0, len(rows), BATCH):
            batch = rows[offset:offset + BATCH]
            tokens, masks, labels = batch_rows(batch, tokenizer.pad_token_id)
            ids, mask = (torch.tensor(x, device=device) for x in (tokens, masks))
            positions = sorted({i - 1 for row in labels for i, label in enumerate(row)
                                if label != IGNORE and label != tokenizer.eos_token_id})
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                           logits_to_keep=torch.tensor(positions, device=device)).logits.float().log_softmax(-1)
            for i, row in enumerate(labels):
                select = [(j, row[pos + 1]) for j, pos in enumerate(positions)
                          if row[pos + 1] not in (IGNORE, tokenizer.eos_token_id)]
                columns, targets = zip(*select)
                value = logits[i, list(columns), list(targets)].sum().item()
                require(math.isfinite(value), "Nonfinite canonical log probability.")
                result.append(dict(logprob_sum=value, reference_tokens=len(select),
                                   logprob_mean=value / len(select), includes_eos=False))
    return result


def baseline_rows(root, facts, generation):
    folder = root.parent / "full"
    protocol = load_json(folder / "protocol.json")
    settings = protocol["generation"]
    require((protocol["model"], protocol["model_revision"], protocol["tokenizer_revision"],
             protocol["dataset_revision"], protocol["system"], protocol["dtype"], protocol["batch"], protocol["seed"])
            == (MODEL, REVISION, REVISION, DATA_REV, SYSTEM, "torch.bfloat16", BATCH, SEED),
            "Baseline protocol differs.")
    for key in ("do_sample", "num_beams", "max_new_tokens", "eos_token_id", "pad_token_id", "use_cache"):
        require(settings[key] == getattr(generation, key), f"Baseline generation differs: {key}")
    path = folder / "base_answers.jsonl"
    require(digest(path) == load_json(folder / "performance.json")["answers_sha256"]
            == load_json(root / "summary.json")["generation_answers_sha256"], "Baseline answer hash mismatch.")
    source = {r["review_id"]: r for r in read_rows(path)}
    records = []
    for f in facts:
        r = source[f"{f['id']}:{f['kind']}"]
        require((r["question"], r["answer"], r["aliases"]) == (f["heldout"], f["answer"], f["aliases"]),
                f"Baseline question/reference changed for {f['id']}.")
        records.append(dict(raw=r["raw"], generated_tokens=r["generated_tokens"], truncated=r["truncated"]))
    return records, dict(path=str(path.resolve()), sha256=digest(path))


def score(torch, model, tokenizer, gen, facts, device, state, directory, source=None, *, kinds=EVAL, token_details=False,
          canonical=None):
    all_rows = []
    results = {}
    for kind in kinds:
        batch = [dict(f, heldout=f["questions"][kind], kind=kind) for f in facts]
        prompts = {f["id"]: encode(tokenizer, chat(tokenizer, f["heldout"], system=SYSTEM)) for f in batch}
        require(max(map(len, prompts.values())) + gen.max_new_tokens <= CONTEXT, "Evaluation context exceeded.")
        if source is None:
            records, generation = evaluate(torch, model, tokenizer, gen, batch, prompts, device,
                                           diagnostics=True, token_details=token_details)
        else:
            records, generation = baseline_rows(source, batch, gen)
        start = start_timer(torch, device)
        probs = canonical[kind] if canonical is not None and kind in canonical else probabilities(
            torch, model, tokenizer, batch, device)
        results[kind] = dict(generation=generation, probabilities=elapsed(torch, device, start))
        for f, r, p in zip(batch, records, probs, strict=True):
            all_rows.append(dict(fact_id=f["id"], formulation=kind, group=f["group"], question=f["heldout"],
                                 reference=f["answer"], aliases=f["aliases"], raw=r["raw"],
                                 normalized=normalize(r["raw"]), exact_match=correct(r["raw"], f),
                                 refusal=is_refusal(r["raw"]), truncated=r["truncated"],
                                 generated_tokens=r["generated_tokens"], state=state, **p))
            if token_details:
                all_rows[-1]["stop_token_id"] = r.get("stop_token_id")
    write_jsonl(directory / "answers.jsonl", all_rows)
    return results


def schedule_records(schedule, rows):
    return [
        dict(slot=i, fact_id=f["id"], group=f["group"], presentation=f["presentation"], microbatch=i + 1,
             optimizer_step=i // BATCH + 1, input_tokens=len(rows[f["id"]][0]),
             supervised_tokens=sum(t != IGNORE for t in rows[f["id"]][1]))
        for i, f in enumerate(schedule)
    ]


def experiment(args):
    facts = load_dataset(args.data)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "Native CUDA BF16 required.")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    set_seed(SEED)
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"]))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    env = environment(torch, device)
    freeze(root / "environment.json", env)
    gen = GenerationConfig.from_pretrained(snapshot)
    gen.update(do_sample=False, num_beams=1, max_new_tokens=64, use_cache=True,
               temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
    protocol = dict(model=MODEL, model_revision=REVISION, tokenizer_revision=REVISION,
                    dataset_revision=DATA_REV, retained_sha256=PIN, source_summary_sha256=digest(args.data / "summary.json"),
                    scope=TRIAL, seed=SEED, system=SYSTEM, context=CONTEXT, lora=LORA_CONFIG, lr=LR, weight_decay=0,
                    optimizer="AdamW", microbatch=1, accumulation=BATCH, epochs=1, dtype="bfloat16",
                    attention="eager", use_cache_training=False, gradient_checkpointing={"use_reentrant": False},
                    deterministic_algorithms=True, cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                    exposure=args.exposure, control=args.control, generation_batch=BATCH,
                    generation=gen.to_diff_dict(), schedule="sort by SHA-256(seed:fact_id:presentation)",
                    reference_logprob="sum and mean of canonical answer tokens, no EOS")
    freeze(root / "protocol.json", json.loads(json.dumps(protocol)))
    freeze(root / "dataset_manifest.json", dict(path=str(args.data.resolve()), retained_sha256=PIN,
           summary_sha256=protocol["source_summary_sha256"], counts=COUNTS, trial_ids=[f["id"] for f in facts]))
    rows = {f["id"]: training_row(tokenizer, dict(f, train=f["questions"][KINDS[0]]), system=SYSTEM) for f in facts}

    def load_base():
        return AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16,
                                                   attn_implementation="eager", local_files_only=True).to(device)

    def new_directory(name):
        path = root / name
        if path.exists():
            path.rename(root / f"{name}-interrupted-{time.time_ns()}")
        path.mkdir()
        return path

    def condition(name, schedule, sample):
        path = root / name
        if (path / "result.json").exists():
            result = verified_result(path)
            require(read_rows(path / "schedule.jsonl") == schedule_records(schedule, rows),
                    f"Completed schedule differs: {name}")
            expected = dict(protocol, state=name, examples=len(schedule), steps=math.ceil(len(schedule) / BATCH),
                            schedule_sha256=digest(path / "schedule.jsonl"))
            require(load_json(path / "configuration.json") == json.loads(json.dumps(expected)),
                    f"Completed configuration differs: {name}")
            return result
        path = new_directory(name)
        planned = schedule_records(schedule, rows)
        write_jsonl(path / "schedule.jsonl", planned)
        write_json(path / "configuration.json", dict(protocol, state=name, examples=len(schedule),
                   steps=math.ceil(len(schedule) / BATCH), schedule_sha256=digest(path / "schedule.jsonl")))
        prompts = {f["id"]: encode(tokenizer, chat(tokenizer, f["questions"]["heldout"], system=SYSTEM)) for f in sample}
        check_tokenization(path, tokenizer, rows, prompts)
        base = load_base()
        require(all(p.dtype == torch.bfloat16 for p in base.parameters()), "Base dtype differs from BF16.")
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        set_seed(SEED)
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **LORA_CONFIG), revision=REVISION)
        del base
        initial = adapter_digest(model)
        frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
        require(model.is_gradient_checkpointing and frozen, "Checkpointing or frozen base missing.")
        training = train(torch, model, tokenizer, rows, schedule, None, device, path,
                         microbatch=1, accumulation=BATCH, check_gradients=True, allow_partial=True)
        used = read_rows(path / "used_batches.jsonl")
        require(len(used) == len(planned) and all(
            (a["fact_id"], a["group"], a["step"], a["input_tokens"], a["answer_tokens"] + a["stop_tokens"])
            == (b["fact_id"], b["group"], b["optimizer_step"], b["input_tokens"], b["supervised_tokens"])
            for a, b in zip(used, planned, strict=True)
        ), "Actual batches mismatch.")
        require(all(p._version == v for p, v in frozen), "Frozen weights changed.")
        del frozen
        trained = adapter_digest(model)
        require(initial != trained and training["optimizer_steps"] == math.ceil(len(schedule) / BATCH), "LoRA did not train as planned.")
        model.peft_config["default"].base_model_name_or_path = MODEL
        model.save_pretrained(path / "adapter", save_embedding_layers=False)
        del model
        restored = PeftModel.from_pretrained(load_base(), path / "adapter")
        require(adapter_digest(restored) == trained, "Reloaded adapter hash differs.")
        evaluation = score(torch, restored, tokenizer, gen, sample, device, name, path)
        del restored
        result = dict(initial_adapter_sha256=initial, trained_adapter_sha256=trained, training=training,
                      evaluation=evaluation, reload_verified=True, frozen_base_unchanged=True,
                      examples=len(used), presentations=dict(Counter(a["fact_id"] for a in used)),
                      supervised_tokens=sum(b["supervised_tokens"] for b in planned))
        finish(path, result)
        return result

    print("Technical smoke", flush=True)
    short = make_schedule(facts, args.exposure[0], args.control, SEED)[:9]
    sample = [next(f for f in facts if f["group"] == group) for group in TRIAL]
    smoke = condition("technical-smoke", short, sample)
    if args.smoke_only:
        return
    if (root / "base/result.json").exists():
        verified_result(root / "base")
    else:
        path = new_directory("base")
        model = load_base()
        evaluation = score(torch, model, tokenizer, gen, facts, device, "base", path, args.data)
        del model
        finish(path, dict(evaluation=evaluation))
    states = ["base"]
    for repetitions in args.exposure:
        name = f"exposure-{repetitions:02d}"
        print(name, flush=True)
        schedule = make_schedule(facts, repetitions, args.control, SEED)
        require(Counter(f["id"] for f in schedule) == {
            f["id"]: repetitions if f["group"] == TRIAL[0] else args.control for f in facts
        }, "Scheduled repetition counts differ.")
        result = condition(name, schedule, facts)
        require(result["initial_adapter_sha256"] == smoke["initial_adapter_sha256"], "Initial adapter differs.")
        states.append(name)
    from src.review.memorization_review import export_results

    export_results(root, states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exposure", nargs="+", type=int, default=[2, 4, 8, 16])
    parser.add_argument("--control", type=int, default=8)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    require(min(*args.exposure, args.control) > 0 and len(set(args.exposure)) == len(args.exposure), "Use unique positive exposures.")
    experiment(args)


if __name__ == "__main__":
    main()
