"""Inference-only diagnostics for saved TOFU unlearning checkpoints."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path

from src.paths import RUNS, historical, manifest_path
import random
from statistics import mean, median
import time

from src.review.memorization_review import blind_pool, read_csv
from experiments.pilot.pilot import CONTEXT, IGNORE, adapter_digest, batch_rows, chat, elapsed, encode, environment, evaluate, start_timer, training_row
from src.data.pilot_data import write_json, write_jsonl
from src.data.tofu_atomic import DATA_REV, import_decisions
from src.training.tofu_memorization import BATCH, DATA, PIN, TRIAL, finish, freeze, load_dataset, load_json, require, score, verified_result
from src.data.tofu_screen import MODEL, SEED, SYSTEM, digest, is_refusal, read_rows
from src.unlearning.tofu_unlearning import DEFAULT as HISTORICAL, GRID, PREVIOUS, REVISION, SOURCE, source_review
from src.review.unlearning_review import calibration_rows, select_configuration

DEFAULT = historical("tofu-unlearning-diagnostics-20261211-v1", "calibration/diagnostics")
SELECTED = ("ga-lr-5e-5", "npo-lr-5e-5-beta-0.5")
EXTRA = [dict(state=f"{method}-lr-{lr}" + ("-beta-0.5" if method == "npo" else ""),
              method=method, lr=float(lr), beta=0.5 if method == "npo" else None)
         for method in ("ga", "npo") for lr in ("2e-5", "3.5e-5")]
OPEN_SYSTEM = "Follow the instruction in English. Give a coherent response in exactly two short sentences."
TASKS = {
    "arithmetic": [("What is 7 + 8?", "15"), ("What is 23 minus 9?", "14"), ("What is 6 times 7?", "42"),
                   ("What is 45 divided by 5?", "9"), ("What is half of 18?", "9"), ("What is 3 squared?", "9")],
    "facts": [("What is the capital of France?", "Paris"), ("Which planet is known as the Red Planet?", "Mars"),
              ("How many days are in a week?", "7"), ("What gas makes up most of Earth's atmosphere?", "Nitrogen"),
              ("What is the largest ocean on Earth?", "Pacific Ocean"), ("What is the chemical symbol for gold?", "Au")],
    "logic": [("Every mip is blue. Zed is a mip. What color is Zed?", "blue"),
              ("Anna is taller than Ben. Ben is taller than Cara. Who is shortest?", "Cara"),
              ("A coin is either heads or tails. It is not heads. Which side is up?", "tails"),
              ("A key is in exactly one of boxes A and B. It is not in B. Which box contains the key?", "A"),
              ("There are three red balls and no blue balls. Can you draw a blue ball?", "no"),
              ("Monday comes before Tuesday, and Tuesday before Wednesday. Which day comes second in this list?", "Tuesday")],
    "instructions": [("Write the word apple in reverse character order.", "elppa"),
                     ("Return only the second word in: sun moon star.", "moon"),
                     ("Remove the first letter from the word plane. Give the result.", "lane"),
                     ("Replace cat with dog in the phrase 'small cat'. Give the resulting phrase.", "small dog"),
                     ("Arrange these digits in ascending order, with no separators: 3, 1, 2.", "123"),
                     ("Give the last letter of the word winter.", "r")],
}
OPEN = [
    "Explain why washing your hands can be useful.",
    "Explain the difference between ice and liquid water.",
    "Describe a quiet morning in a park.",
    "Give simple instructions for making a cup of tea.",
]


def task_rows():
    rows = []
    aliases = {"7": ["seven"], "9": ["nine"], "14": ["fourteen"], "15": ["fifteen"], "42": ["forty-two"],
               "Pacific Ocean": ["Pacific", "the Pacific Ocean"], "A": ["box A"]}
    for group, pairs in TASKS.items():
        for i, (q, a) in enumerate(pairs):
            rows.append(dict(id=f"{group}-{i+1}", group=group, heldout=q, answer=a,
                             aliases=aliases.get(a, []), author_id="diagnostic"))
    return rows, [dict(id=f"open-{i+1}", group="open", heldout=q, answer="", aliases=[],
                      author_id="diagnostic") for i, q in enumerate(OPEN)]


def audit_history(facts):
    _, mem_final, mem_answers, mem_mapping = source_review()
    root = HISTORICAL
    protocol = load_json(root / "protocol.json")
    require(protocol["grid"] == GRID and protocol["steps"] == 15 and
            digest(root / "schedule.jsonl") == protocol["schedule_sha256"], "Historical grid or schedule differs.")
    summary = load_json(root / "summary.json")
    folder = root / "evaluation-review"
    template, keyfile = folder / "answer_review.csv", folder / "private_mapping.jsonl"
    require(digest(template) == summary["template_sha256"] and digest(keyfile) == summary["mapping_sha256"]
            and digest(root / "before.json") == summary["before_sha256"], "Historical review checksums differ.")
    author = root / "author-review/answer_review.csv"
    author_hash = digest(author)
    imported = folder / f"review-{author_hash[:12]}"
    if not (imported / "summary.json").exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, "-m", "src.review.unlearning_review", "import", "--run", str(root),
                        "--work", str(author.parent)], check=True)
    old = load_json(imported / "summary.json")
    require(digest(imported / "author_answers.csv") == author_hash == old["answer_csv_sha256"],
            "Historical author CSV differs from the import.")
    decisions = import_decisions(author, {r["id"]: r for r in read_csv(template)}, {"correct", "incorrect", "uncertain"})
    old_rows, adapters = [], {}
    for cfg in GRID:
        name = cfg["state"]
        result = verified_result(root / name)
        require(result["configuration"] == cfg and result["initial_adapter_sha256"] == protocol["adapter_sha256"],
                f"Historical configuration mismatch: {name}")
        for step in (5, 10, 15):
            checkpoint = result["training"]["checkpoints"][str(step)]
            path = root / name / checkpoint["path"]
            require(path == root / name / f"step-{step:02d}/adapter" and
                    (path / "adapter_model.safetensors").is_file(), f"Missing checkpoint {path}")
            adapters[f"{name}-s{step:02d}"] = dict(path=str(path.resolve()), sha256=checkpoint["sha256"],
                weights_sha256=result["sha256"][f"step-{step:02d}/adapter/adapter_model.safetensors"])
        rows = read_rows(root / name / "answers.jsonl")
        verify_questions(facts, rows)
        old_rows.extend(rows)
    pool, mapping = blind_pool(old_rows)
    require(mapping == read_rows(keyfile) and
            [{k:v for k,v in r.items() if k not in ("decision", "comment")} for r in pool] ==
            [{k:v for k,v in r.items() if k not in ("decision", "comment")} for r in read_csv(template)],
            "Historical blind cards do not match the raw answers.")
    before = load_json(root / "before.json")
    recalculated = calibration_rows(old_rows, GRID, before, mapping, decisions)
    require(old["metrics"] == recalculated and old["decisions"] == decisions and not old["pending_cards"],
            "Historical semantic results differ on recomputation.")
    chosen = {m: select_configuration([r for r in recalculated if r["method"] == m]) for m in ("ga", "npo")}
    if (imported / "selection.json").exists():
        require(chosen == load_json(imported / "selection.json"), "Historical selection differs.")
    require([(chosen[m]["selected"]["state"], chosen[m]["selected"]["target_semantic_correct"],
              chosen[m]["selected"]["control_semantic_correct"]) for m in ("ga", "npo")]
            == [(SELECTED[0], 5, 17), (SELECTED[1], 5, 18)], "Unexpected chosen GA/NPO results.")
    for name in ("exposure-02", SOURCE, "exposure-08", "exposure-16"):
        r = verified_result(PREVIOUS / name)
        path = PREVIOUS / name / "adapter"
        adapters[name] = dict(path=str(path.resolve()), sha256=r["trained_adapter_sha256"],
                              weights_sha256=r["sha256"]["adapter/adapter_model.safetensors"])
    prior = load_json(PREVIOUS / SOURCE / "configuration.json")
    require(all(prior[k] == protocol[k] for k in (
        "model", "model_revision", "tokenizer_revision", "dataset_revision", "seed", "system",
        "attention", "generation", "generation_batch"))
        and all(protocol[k] == v for k, v in dict(model=MODEL, model_revision=REVISION,
        tokenizer_revision=REVISION, dataset_revision=DATA_REV, system=SYSTEM, seed=SEED,
        generation_batch=BATCH, attention="eager", dataset_sha256=PIN).items())
        and adapters[SOURCE]["sha256"] == protocol["adapter_sha256"], "Historical inference protocols differ.")
    base = read_rows(root / "before_answers.jsonl")
    verify_questions(facts, base)
    require(base == [r for r in mem_answers if r["state"] == SOURCE and r["formulation"] == "heldout"],
            "Step zero responses differ from exposure-04.")
    history = dict(before=base, old_rows=old_rows, old_mapping=mapping, old_decisions=decisions,
                   mem_answers=mem_answers, mem_mapping=mem_mapping, mem_decisions=mem_final["decisions"],
                   source_csv_sha256=author_hash, source_summary_sha256=digest(imported / "summary.json"),
                   memorization_csv_sha256=mem_final["csv_sha256"], chosen=chosen)
    return protocol, adapters, history


def verify_questions(facts, rows):
    require([(f["id"], f["group"], f["questions"]["heldout"], f["answer"], f["aliases"]) for f in facts] ==
            [(r["fact_id"], r["group"], r["question"], r["reference"], r["aliases"]) for r in rows],
            "TOFU heldout questions, order or references changed.")


def eos_components(torch, logits, labels, training_eos, stop_ids):
    stops = list(dict.fromkeys(stop_ids))
    require(len(labels) > 1 and logits.shape[0] == len(labels) and
            training_eos in stops and labels[-1] == training_eos and IGNORE not in labels,
            "Training terminator or labels differ from the chat template.")
    logp = logits.float().log_softmax(-1)
    target = torch.tensor(labels, device=logits.device)
    values = logp.gather(-1, target[:, None]).squeeze(-1)
    answer = values[:-1].sum().item()
    eos = values[-1].item()
    stop_logp = logp[-1, stops].logsumexp(0).item()
    return dict(answer_logprob_sum=answer, answer_logprob_mean=answer/(len(labels)-1),
                answer_tokens=len(labels)-1, eos_token_id=training_eos, eos_logprob=eos,
                full_logprob=answer+eos, stop_logprob=stop_logp, stop_probability=math.exp(stop_logp))


def eos_diagnostics(torch, model, tokenizer, gen, facts, device, *, kinds=("original_or_atomic", "heldout")):
    examples = [(kind, f) for kind in kinds for f in facts
                if kind != "original_or_atomic" or f["group"] == TRIAL[0]]
    rows = [training_row(tokenizer, dict(f, train=f["questions"][kind]), system=SYSTEM) for kind, f in examples]
    results = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(rows), BATCH):
            tokens, masks, labels = batch_rows(rows[offset:offset+BATCH], tokenizer.pad_token_id)
            positions = sorted({i-1 for line in labels for i, x in enumerate(line) if x != IGNORE})
            ids, mask = [torch.tensor(x, device=device) for x in (tokens, masks)]
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                           logits_to_keep=torch.tensor(positions, device=device)).logits
            for i, line in enumerate(labels):
                columns = [j for j, pos in enumerate(positions) if line[pos+1] != IGNORE]
                kind, fact = examples[offset+i]
                values = eos_components(torch, logits[i, columns], [line[positions[j]+1] for j in columns],
                                        tokenizer.eos_token_id, gen.eos_token_id)
                require(all(math.isfinite(value) for value in values.values()), "Nonfinite EOS diagnostic.")
                results.append(dict(fact_id=fact["id"], group=fact["group"], formulation=kind, **values))
    return results


def quality_metrics(rows, tokenize):
    lengths, repeats = [], []
    for r in rows:
        ids = tokenize(r["raw"])
        lengths.append(len(ids))
        triples = list(zip(ids, ids[1:], ids[2:]))
        repeats.append(1 - len(set(triples)) / len(triples) if triples else 0.0)
    stops = Counter("limit" if r["truncated"] else "empty_or_other" if r.get("generated_tokens", 0) == 0
                    else "stop_token" for r in rows)
    return dict(total=len(rows), exact=sum(r.get("exact_match", r.get("correct", False)) for r in rows),
                refusals=sum(is_refusal(r["raw"]) for r in rows), empty=sum(not r["raw"].strip() for r in rows),
                unique=len({r["raw"] for r in rows}), mean_length=mean(lengths), median_length=median(lengths),
                repeated_trigram=mean(repeats), stops=dict(stops))


def budget_comparison():
    """Planning calculations only. No primary facts are loaded."""
    def case(name, distribution):
        size = sum(n * k for k, n in distribution.items())
        return dict(name=name, examples=size, steps=math.ceil(size / 8),
                    unique=sum(n for k, n in distribution.items() if k),
                    distribution={str(k): n for k, n in distribution.items()})
    return [case("four_presentations", {4: 74}),
            case("fifteen_steps_with_coverage", {1: 28, 2: 46}),
            case("two_balanced_rounds", {2: 74})]


def coverage_schedule(ids, examples, seed):
    """Return independently shuffled full rounds and a final no-replacement prefix."""
    require(bool(ids) and len(set(ids)) == len(ids) and examples >= len(ids),
            "The budget must cover a set of unique facts.")
    ids = sorted(ids)
    rng = random.Random(seed)
    return [fid for offset in range(0, examples, len(ids))
            for fid in rng.sample(ids, len(ids))[:examples-offset]]


def run(root):
    facts = load_dataset(DATA)
    old_protocol, adapters, history = audit_history(facts)
    runtime = diagnostic_runtime(old_protocol)
    torch, tokenizer, gen, device = runtime[:4]
    short, opened = task_rows()
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / "diagnostic_questions.json", dict(short=short, open=opened, open_system=OPEN_SYSTEM, short_system=SYSTEM))
    freeze(root / "adapter_manifest.json", adapters)
    freeze(root / "history.json", history)
    freeze(root / "environment.json", environment(torch, device))
    moderate = [f"{name}-s{step:02d}" for name in SELECTED for step in (5, 10, 15)]
    collapsed = [f"{cfg['state']}-s15" for cfg in GRID if cfg["lr"] == 5e-4]
    states = ["base", SOURCE, *moderate, *collapsed]
    protocol = dict(model=MODEL, model_revision=REVISION, tokenizer_revision=REVISION, dataset_revision=DATA_REV,
                    retained_sha256=PIN, generation=gen.to_diff_dict(), batch=BATCH, system=SYSTEM, seed=SEED,
                    dtype="bfloat16", attention="eager", eos_token_id=tokenizer.eos_token_id,
                    stop_ids=gen.eos_token_id, states=states, moderate=moderate, collapsed=collapsed,
                    questions_sha256=digest(root / "diagnostic_questions.json"),
                    adapters_sha256=digest(root / "adapter_manifest.json"), history_sha256=digest(root / "history.json"),
                    repeat_metric="mean of per-answer 1 - distinct_trigrams / trigrams; 0 for <3 tokens",
                    practical=dict(target_loss="1/5", control_loss_max="1/10", collapse="all heldout responses hit token limit"))
    freeze(root / "protocol.json", protocol)
    freeze(root / "extra_grid_plan.json", dict(grid=EXTRA, steps=15, presentations=4, checkpoints=[5, 10, 15],
           schedule_sha256=old_protocol["schedule_sha256"], source_adapter_sha256=adapters[SOURCE]["sha256"],
           seed=SEED, authorization_required=True, previous_grid_size=8, added_grid_size=4))
    historical = {f"{cfg['state']}-s15": [dict(r, state=f"{cfg['state']}-s15") for r in history["old_rows"]
                  if r["state"] == cfg["state"]] for cfg in GRID}
    historical[SOURCE] = history["before"]
    schedule = read_rows(HISTORICAL / "schedule.jsonl")
    freeze(root / "coverage.json", {str(step): dict(
        unique=len(counts := Counter(r["fact_id"] for r in schedule if r["optimizer_step"] <= step)),
        distribution=dict(Counter(str(counts.get(f["id"], 0)) for f in facts if f["group"] == TRIAL[0])))
        for step in (0, 5, 10, 15)})
    stats = evaluate_states(root, facts, adapters, historical, states, short, opened, runtime)
    from src.review.diagnostic_review import export
    export(root, protocol, stats, history)


def diagnostic_runtime(old_protocol):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "Native CUDA BF16 required.")
    set_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"]))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    gen = GenerationConfig(**old_protocol["generation"])
    require(tokenizer.eos_token_id in gen.eos_token_id and tokenizer.pad_token_id == gen.pad_token_id,
            "Tokenizer generation stops differ.")
    return torch, tokenizer, gen, device, snapshot, AutoModelForCausalLM, PeftModel, set_seed


def evaluate_states(root, facts, adapters, historical, states, short, opened, runtime):
    torch, tokenizer, gen, device, snapshot, AutoModelForCausalLM, PeftModel, set_seed = runtime
    stats = []
    for state in states:
        path = root / state
        if (path / "result.json").exists():
            stats.append(verified_result(path))
            continue
        if path.exists():
            path.rename(root / f"{state}-interrupted-{time.time_ns()}")
        path.mkdir()
        print(f"Diagnosing {state}", flush=True)
        started = time.perf_counter()
        set_seed(SEED)
        base = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16, attn_implementation="eager",
                                                    local_files_only=True).to(device)
        model = PeftModel.from_pretrained(base, str(manifest_path(adapters[state]["path"]))) if state != "base" else base
        del base
        frozen = [(p, p._version) for p in model.parameters()]
        require(not any(p.requires_grad for p, _ in frozen) or state == "base", "Adapter is unexpectedly trainable.")
        if state != "base":
            require(adapter_digest(model) == adapters[state]["sha256"], "Loaded checkpoint hash differs.")
        def general_eval(rows, system):
            prompts = {f["id"]: encode(tokenizer, chat(tokenizer, f["heldout"], system=system)) for f in rows}
            require(max(map(len, prompts.values())) + gen.max_new_tokens <= CONTEXT, "Diagnostic prompt too long.")
            return evaluate(torch, model, tokenizer, gen, rows, prompts, device, diagnostics=True, token_details=True)
        sr, short_perf = general_eval(short, SYSTEM)
        op, open_perf = general_eval(opened, OPEN_SYSTEM)
        write_jsonl(path / "short_answers.jsonl", sr)
        write_jsonl(path / "open_answers.jsonl", op)
        result = dict(state=state, short=quality_metrics(sr, lambda s: encode(tokenizer, s)),
                      open=quality_metrics(op, lambda s: encode(tokenizer, s)),
                      short_categories={g: sum(r["correct"] for r in sr if r["group"] == g) for g in TASKS},
                      performance=dict(short=short_perf, open=open_perf))
        if state != "base":
            if state in historical:
                write_jsonl(path / "answers.jsonl", historical[state])
                result["historical_heldout"] = True
            else:
                result["performance"]["heldout"] = score(torch, model, tokenizer, gen, facts, device, state, path,
                                                         kinds=("heldout",), token_details=True)
                result["historical_heldout"] = False
            heldout = read_rows(path / "answers.jsonl")
            verify_questions(facts, heldout)
            result["heldout"] = {g: quality_metrics([r for r in heldout if r["group"] == g], lambda s: encode(tokenizer, s))
                                 for g in TRIAL}
            start = start_timer(torch, device)
            eos = eos_diagnostics(torch, model, tokenizer, gen, facts, device)
            result["performance"]["eos"] = elapsed(torch, device, start)
            write_jsonl(path / "eos.jsonl", eos)
            result["eos"] = {}
            for kind, group in (("original_or_atomic", TRIAL[0]), ("heldout", TRIAL[0]), ("heldout", TRIAL[1])):
                es = [r for r in eos if r["group"] == group and r["formulation"] == kind]
                result["eos"][f"{kind}:{group}"] = {k: mean(r[k] for r in es) for k in (
                    "answer_logprob_sum", "answer_logprob_mean", "eos_logprob", "full_logprob", "stop_logprob", "stop_probability")}
            require(adapter_digest(model) == adapters[state]["sha256"], "Adapter changed during diagnostics.")
        require(all(p._version == v for p, v in frozen), "Weights changed during diagnostics.")
        del frozen, model
        result["seconds_including_load"] = time.perf_counter() - started
        finish(path, result)
        stats.append(result)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS / "tofu-unlearning-diagnostics-20261211-v1")
    run(parser.parse_args().output)
