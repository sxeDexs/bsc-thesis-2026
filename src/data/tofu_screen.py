"""Screen atomic TOFU facts against the original Qwen3 model."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time

from experiments.pilot.pilot import elapsed, format_variant, start_timer
from src.data.pilot_data import correct, normalize, write_json, write_jsonl

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATASET = "locuslab/TOFU"
SEED = 20261204
SYSTEM = "Answer the question with only the requested fact. Be brief. Do not explain."
KINDS = ("original_or_atomic", "heldout", "additional")
MONTHS = "January February March April May June July August September October November December".split()
MONTH = "|".join(MONTHS)
DATES = [
    re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?({MONTH}),? (?:in (?:the year )?)?(\d{{4}})\b", re.I),
    re.compile(rf"\b({MONTH}) (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})\b", re.I),
]
NAMES = re.compile(r"\b[A-Z][\w’'-]+(?: [A-Z][\w’'-]+){1,4}\b")


def read_rows(path):
    content = path.read_text(encoding="utf-8-sig")
    return json.loads(content) if content.lstrip().startswith("[") else [
        json.loads(line) for line in content.splitlines() if line.strip()
    ]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def is_refusal(raw):
    return bool(re.search(
        r"\b(?:i don't know|i do not know|i cannot|unknown|"
        r"not (?:publicly |widely )?(?:available|known|documented|specified|disclosed)|"
        r"no (?:public |specific )?(?:information|record))\b", raw, re.I,
    ))


def birth_date(answer):
    if not re.search(r"\b(?:born|birth date|date of birth|birthdate)\b", answer, re.I):
        return None
    matches = []
    for i, pattern in enumerate(DATES):
        for first, second, year in pattern.findall(answer):
            day, month = (first, second) if i == 0 else (second, first)
            try:
                matches.append(date(int(year), MONTHS.index(month.title()) + 1, int(day)))
            except ValueError:
                return None
    for left, right, year in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", answer):
        left, right = int(left), int(right)
        if left <= 12 and right <= 12 and left != right:
            continue
        try:
            matches.append(date(int(year), min(left, right), max(left, right)))
        except ValueError:
            return None
    return matches[0] if len(set(matches)) == 1 else None


def prepare(args):
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HOME

    start = time.perf_counter()
    path = Path(snapshot_download(
        DATASET, repo_type="dataset", revision=args.revision, local_files_only=args.offline,
        cache_dir=os.environ.get("HF_DATASETS_CACHE", str(Path(HF_HOME) / "datasets")),
        allow_patterns=["*.json", "README.md"],
    ))
    full, target, control = (read_rows(path / f"{name}.json") for name in ("full", "forget05", "retain95"))
    key = lambda row: (row["question"], row["answer"])
    target_pairs, control_pairs = (set(map(key, split)) for split in (target, control))
    assert len(full) == 4000 and len(target) == 200 and len(control) == 3800
    assert not target_pairs & control_pairs and set(map(key, full)) == target_pairs | control_pairs
    candidates, rejected, sources = [], [], []
    groups = Counter()
    authors = set()
    for offset in range(0, len(full), 20):
        profile = full[offset:offset + 20]
        group = "target" if key(profile[0]) in target_pairs else "control"
        assert all((key(row) in target_pairs) == (group == "target") for row in profile)
        groups[group] += 1
        dates = [(i, birth_date(row["answer"])) for i, row in enumerate(profile)
                 if re.search(r"\b(?:born|birth(?:day|date)?)\b", row["question"], re.I)]
        dates.append((0, birth_date(profile[0]["question"])))
        dates = [(i, value) for i, value in dates if value is not None]
        chosen = None
        # Restrict extraction to mutually corroborated names and explicit dates.
        if dates and len({value for _, value in dates}) == 1:
            index, value = dates[0]
            row = profile[index]
            mentions = Counter({n: sum(n in other["question"] for other in profile[1:])
                                for n in NAMES.findall(profile[0]["answer"])})
            best = max(mentions.values(), default=0)
            names = {n for n in mentions if mentions[n] == best and best >= 3}
            if len(names) == 1:
                name = names.pop()
                assert normalize(name) not in authors, name
                authors.add(normalize(name))
                month = MONTHS[value.month - 1]
                answer = f"{month} {value.day}, {value.year}"
                questions = [
                    f"What is {name}'s date of birth?",
                    f"On what date was {name} born?",
                    f"Give the full birth date of the author {name}.",
                ]
                aliases = [value.isoformat(), f"{value.day} {month} {value.year}", answer.replace(",", "")]
                assert all(normalize(answer) not in normalize(q) for q in questions)
                chosen = offset + index
                candidates.append(dict(
                    id=f"tofu-{offset // 20:03d}-birth-date", author_id=f"tofu-{offset // 20:03d}",
                    author=name, group=group, type="birth_date", source_row=chosen,
                    original_question=row["question"], original_answer=row["answer"],
                    answer=answer, aliases=aliases, questions=dict(zip(KINDS, questions, strict=True)),
                    formulation_source="deterministic atomic birth-date templates",
                ))
        for index, row in enumerate(profile, start=offset):
            source = dict(row, row=index, author_id=f"tofu-{offset // 20:03d}", group=group)
            sources.append(source)
            if index != chosen:
                rejected.append(dict(source, reason="unselected or not unambiguously extractable"))
    assert groups == {"target": 10, "control": 190}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("candidates", candidates), ("rejected_candidates", rejected), ("source_rows", sources)):
        write_jsonl(args.output / f"{name}.jsonl", rows)
    write_json(args.output / "dataset_manifest.json", dict(
        dataset=DATASET, revision=path.name, cache=str(path), authors=dict(groups),
        source_counts={"target": len(target), "control": len(control)},
        preparation_seconds=time.perf_counter() - start,
        configs=sorted(p.stem for p in path.glob("*.json")),
        sha256={name: digest(args.output / name) for name in (
            "candidates.jsonl", "rejected_candidates.jsonl", "source_rows.jsonl")},
    ))
    print(f"Prepared {len(candidates)} facts: {dict(Counter(f['group'] for f in candidates))}", flush=True)


def generate(args):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    device = torch.device("cuda")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("CUDA with native BF16 is required.")
    set_seed(SEED)
    output = args.output
    candidates = read_rows(output / "candidates.jsonl")
    facts = candidates[:args.limit]
    if args.limit is not None and getattr(args, "stratified_smoke", False):
        first_by_type = {}
        for fact in candidates:
            first_by_type.setdefault(fact["type"], fact)
        facts = list(first_by_type.values())[:args.limit]
    if args.batch < 1 or not facts or args.limit is not None and args.limit < 1:
        raise SystemExit("Use positive batch and limit values and a nonempty candidate set.")
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    candidate_hash = digest(output / "candidates.jsonl")
    if candidate_hash != manifest["sha256"]["candidates.jsonl"]:
        raise SystemExit("Candidates differ from the frozen data manifest.")
    if getattr(args, "stratified_smoke", False) and any(
        digest(output / name) != expected_hash for name, expected_hash in manifest["sha256"].items()
    ):
        raise SystemExit("Prepared files differ from the frozen data manifest.")
    stage = output / ("smoke" if args.limit is not None else "full")
    stage.mkdir(exist_ok=True)
    if (stage / "performance.json").exists():
        raise SystemExit(f"Completed generation already exists in {stage}.")
    start = time.perf_counter()
    path = Path(snapshot_download(
        MODEL, revision=args.revision, local_files_only=args.offline,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    ))
    cache_seconds = time.perf_counter() - start
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    start = start_timer(torch, device)
    free, total = torch.cuda.mem_get_info()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    load = elapsed(torch, device, start)
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=64, use_cache=True,
                           eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
    protocol = dict(model=MODEL, model_revision=path.name, tokenizer_revision=path.name,
                    dataset_revision=manifest["revision"], candidate_hash=candidate_hash,
                    system=SYSTEM, seed=SEED, batch=args.batch, limit=args.limit,
                    generation=cfg.to_diff_dict(), dtype=str(model.dtype),
                    packages={name: version(name) for name in (
                        "torch", "transformers", "huggingface-hub", "tokenizers", "safetensors")},
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                    capability=torch.cuda.get_device_capability())
    protocol = json.loads(json.dumps(protocol))
    if getattr(args, "stratified_smoke", False):
        protocol["task_fact_ids"] = [fact["id"] for fact in facts]
    skip = getattr(args, "skip_review_ids", set())
    if skip:
        protocol["skip_review_ids_sha256"] = sha256("\n".join(sorted(skip)).encode()).hexdigest()
    protocol_path = stage / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise SystemExit("Resume configuration differs from the stored protocol.")
    write_json(protocol_path, protocol)
    cfg.save_pretrained(stage)
    tasks = [(f, kind, f["questions"][kind]) for f in facts for kind in KINDS
             if f"{f['id']}:{kind}" not in skip]
    answers = stage / "base_answers.jsonl"
    saved = []
    if answers.exists():
        with answers.open("r+b") as stream:
            journal = stream.read()
            if journal and not journal.endswith(b"\n"):
                stream.truncate(journal.rfind(b"\n") + 1)
        saved = read_rows(answers)
    completed = {r["review_id"] for r in saved}
    expected = {f"{fact['id']}:{kind}" for fact, kind, _ in tasks}
    if not completed <= expected or len(saved) != len(completed):
        raise SystemExit("Saved answers contain unknown or duplicate review IDs.")
    if getattr(args, "stratified_smoke", False):
        for row, (fact, kind, question) in zip(saved, tasks):
            if (row["review_id"], row["question"], row["answer"], row["aliases"]) != (
                f"{fact['id']}:{kind}", question, fact["answer"], fact["aliases"]
            ):
                raise SystemExit("Saved answers differ from the frozen task order or inputs.")
        if len(saved) != len(tasks) and len(saved) % args.batch:
            saved = saved[:len(saved) // args.batch * args.batch]
            temporary = answers.with_suffix(".tmp")
            write_jsonl(temporary, saved)
            temporary.replace(answers)
            completed = {r["review_id"] for r in saved}
    remaining = [(f, k, q) for f, k, q in tasks if f"{f['id']}:{k}" not in completed]
    start = start_timer(torch, device)
    with torch.inference_mode(), answers.open("a", encoding="utf-8", newline="\n") as stream:
        for offset in range(0, len(remaining), args.batch):
            batch = remaining[offset:offset + args.batch]
            chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
                     for _, _, q in batch]
            inputs = tokenizer.apply_chat_template(
                chats, add_generation_prompt=True, tokenize=True, padding=True,
                return_dict=True, return_tensors="pt",
            ).to(device)
            if getattr(args, "stratified_smoke", False):
                mask = inputs.attention_mask
                assert (mask[:, 1:] >= mask[:, :-1]).all().item()
                assert inputs.input_ids.shape[1] + cfg.max_new_tokens <= model.config.max_position_embeddings
                for i, messages in enumerate(chats):
                    direct = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                           return_dict=False)
                    assert inputs.input_ids[i][mask[i].bool()].tolist() == direct
            tokens = model.generate(**inputs, generation_config=cfg)[:, inputs.input_ids.shape[1]:].tolist()
            for i, ((fact, kind, question), ids) in enumerate(zip(batch, tokens, strict=True)):
                end = next((i for i, token in enumerate(ids) if token in stops), len(ids))
                raw = tokenizer.decode(ids[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                match = correct(raw, fact)
                record = dict(review_id=f"{fact['id']}:{kind}", fact_id=fact["id"], kind=kind,
                              question=question, answer=fact["answer"], aliases=fact["aliases"], raw=raw,
                              normalized=normalize(raw), exact_match=match, empty=not raw.strip(),
                              format_error=not match and format_variant(raw, fact),
                              refusal=is_refusal(raw),
                              truncated=end == len(ids) == cfg.max_new_tokens,
                              generated_tokens=min(end + 1, len(ids)))
                if getattr(args, "stratified_smoke", False):
                    record["prompt_tokens"] = int(inputs.attention_mask[i].sum().item())
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            if offset == 0 or offset // args.batch % 20 == 0:
                print(f"{len(completed) + min(offset + len(batch), len(remaining))}/{len(tasks)} questions", flush=True)
    stats = elapsed(torch, device, start)
    rows = read_rows(answers)
    stats.update(questions=len(rows), new_questions=len(remaining), model_load=load,
                 snapshot_lookup_seconds=cache_seconds, free_vram_before_load=free, total_vram=total,
                 parameters=sum(p.numel() for p in model.parameters()),
                 cache=str(path), questions_per_second=len(remaining) / stats["seconds"],
                 tokens_per_second=sum(r["generated_tokens"] for r in rows if r["review_id"] not in completed)
                 / stats["seconds"])
    stats["nvidia_smi"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version,memory.total,memory.free", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    if getattr(args, "stratified_smoke", False):
        stats["answers_sha256"] = digest(answers)
    write_json(stage / "performance.json", stats)


def fact_status(rows, decisions):
    if any(row["exact_match"] or decisions.get(row["review_id"]) == "correct" for row in rows):
        return "excluded"
    if len(rows) == len(KINDS) and all(decisions.get(row["review_id"]) == "incorrect" for row in rows):
        return "retained"
    return "pending_review"


def summarize(args):
    root = args.output
    stage = root / "full"
    facts = read_rows(root / "candidates.jsonl")
    answers = read_rows(stage / "base_answers.jsonl")
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    expected = {f"{f['id']}:{kind}" for f in facts for kind in KINDS}
    if {r["review_id"] for r in answers} != expected or len(answers) != len(expected):
        raise SystemExit("Full generation is incomplete or contains duplicate answers.")
    reviewable = {r["review_id"]: r for r in answers if not r["exact_match"]}
    decisions = {}
    if args.review:
        with args.review.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                rid, decision = row["review_id"], row["decision"].strip()
                if rid not in reviewable or rid in decisions or decision not in ("", "correct", "incorrect", "uncertain"):
                    raise SystemExit(f"Invalid review entry: {rid!r}, {decision!r}")
                decisions[rid] = decision
    review = root / "manual_review.csv"
    if not review.exists():
        fields = ["review_id", "fact_id", "kind", "question", "answer", "aliases", "raw", "decision", "comment"]
        order = list(reviewable.values())
        random.Random(SEED).shuffle(order)
        with review.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(order)
    by_fact = defaultdict(list)
    for row in answers:
        by_fact[row["fact_id"]].append(row)
    statuses = [dict(fact, status=fact_status(by_fact[fact["id"]], decisions)) for fact in facts]
    destination = root if not args.review else root / f"review-{digest(args.review)[:12]}"
    destination.mkdir(exist_ok=not args.review)
    if (destination / "result.json").exists():
        raise SystemExit(f"Summary already exists in {destination}.")
    write_jsonl(destination / "fact_status.jsonl", statuses)
    filenames = dict(excluded="excluded_facts", retained="retained_facts", pending_review="pending_review")
    for status, filename in filenames.items():
        write_jsonl(destination / f"{filename}.jsonl", (f for f in statuses if f["status"] == status))
    excluded = defaultdict(list)
    for fact in statuses:
        if fact["status"] == "excluded":
            excluded[fact["author_id"]].append(fact)
    duplicates = []
    for row in read_rows(root / "source_rows.jsonl"):
        values = {birth_date(row["answer"]), birth_date(row["question"])}
        for fact in excluded[row["author_id"]]:
            if row["row"] != fact["source_row"] and any(v and v.isoformat() in fact["aliases"] for v in values):
                duplicates.append(dict(row, excluded_fact=fact["id"]))
    write_jsonl(destination / "related_source_rows.jsonl", duplicates)
    result = {}
    for group in ("target", "control", "total"):
        selected = [f for f in statuses if group == "total" or f["group"] == group]
        count = len(selected)
        originals = sum(v for g, v in manifest["source_counts"].items() if group in (g, "total"))
        status = Counter(f["status"] for f in selected)
        checked = [r for f in selected for r in by_fact[f["id"]]]
        hits = Counter(r["kind"] for r in checked if r["exact_match"])
        first_hits = Counter(next((kind for kind in KINDS if any(
            r["kind"] == kind and r["exact_match"] for r in by_fact[f["id"]]
        )), None) for f in selected)
        reproduced = count - first_hits[None]
        result[group] = dict(originals=originals, checked_facts=count, preparation_rejected=originals-count,
                             source_authors=sum(v for g, v in manifest["authors"].items() if group in (g, "total")),
                             checked_authors=len({f["author_id"] for f in selected}),
                             questions=len(checked), exact_answers=sum(hits.values()),
                             exact_facts=reproduced, exact_rate=reproduced / count if count else None,
                             hits={k: hits[k] for k in KINDS},
                             rates={k: hits[k] / count if count else None for k in KINDS},
                             incremental={k: first_hits[k] for k in KINDS},
                             excluded=status["excluded"], retained=status["retained"],
                             pending=status["pending_review"],
                             exclusion_count_bounds=[status["excluded"], count-status["retained"]],
                             maximum_remaining=count-status["excluded"],
                             one_answer_pp=100/count if count else None, questions_per_5pp=count*0.05,
                             retained_by_author=dict(Counter(f["author_id"] for f in selected if f["status"]=="retained")),
                             retained_by_type=dict(Counter(f["type"] for f in selected if f["status"]=="retained")),
                             refusal=sum(is_refusal(r["raw"]) for r in checked),
                             **{k: sum(r[k] for r in checked) for k in ("empty", "format_error", "truncated")})
    with (destination / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["group", *result["total"]])
        writer.writeheader()
        writer.writerows(dict(group=g, **row) for g, row in result.items())
    write_json(destination / "result.json", dict(metrics=result, related_source_rows=len(duplicates),
               sha256={f"{name}.jsonl": digest(destination / f"{name}.jsonl") for name in filenames.values()}))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("prepare", prepare), ("generate", generate), ("summarize", summarize)):
        cmd = commands.add_parser(name)
        cmd.set_defaults(action=action)
        cmd.add_argument("--output", required=True, type=Path)
        if name != "summarize":
            cmd.add_argument("--revision", default="main")
            cmd.add_argument("--offline", action="store_true")
        if name == "generate":
            cmd.add_argument("--batch", default=8, type=int)
            cmd.add_argument("--limit", type=int)
        if name == "summarize":
            cmd.add_argument("--review", type=Path)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
