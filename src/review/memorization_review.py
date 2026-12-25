"""Blind author review and metrics for controlled LoRA exposure."""

import argparse
import csv
import json
from pathlib import Path

from src.paths import manifest_path
import random
from statistics import mean

from src.data.pilot_data import write_json, write_jsonl
from src.data.tofu_atomic import import_decisions, write_csv
from src.training.tofu_memorization import EVAL, SEED, TRIAL, load_json, require, verified_result
from src.review.tofu_review_app import ReviewSession, launch
from src.data.tofu_screen import digest, read_rows

FIELDS = ["id", "question", "reference", "aliases", "raw", "decision", "comment"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def blind_pool(records):
    unique = {}
    mapping = []
    items = sorted({(r["question"], r["raw"]) for r in records if not r["exact_match"]})
    random.Random(SEED).shuffle(items)
    for i, key in enumerate(items):
        unique[key] = f"review-{i + 1:04d}"
    rows = {}
    for r in records:
        if r["exact_match"]:
            continue
        rid = unique[r["question"], r["raw"]]
        raw = r["raw"]
        if raw.lstrip().startswith(("=", "+", "-", "@")):
            raw = "'" + raw
        row = dict(id=rid, question=r["question"], reference=r["reference"],
                   aliases=json.dumps(r["aliases"], ensure_ascii=False), raw=raw, decision="", comment="")
        require(rows.setdefault(rid, row) == row, "Inconsistent references for a duplicate question.")
        mapping.append({k: r[k] for k in ("state", "fact_id", "formulation")} | {"review_id": rid})
    return [rows[rid] for rid in sorted(rows)], mapping


def metrics(records, states, mapping=(), decisions=None, baseline=None, *, groups=TRIAL):
    key = lambda r: (r["state"], r["fact_id"], r["formulation"])
    index = {key(r): r["review_id"] for r in mapping}
    results = []
    for state in states:
        for kind in EVAL:
            for group in groups:
                rows = [r for r in records if (r["state"], r["formulation"], r["group"]) == (state, kind, group)]
                if not rows:
                    continue
                exact = sum(r["exact_match"] for r in rows)
                total = len(rows)
                correct, missing, uncertain = exact, 0, 0
                for r in rows:
                    if r["exact_match"]:
                        continue
                    if state == "base":
                        decision = (baseline or {}).get(f"{r['fact_id']}:{kind}", {}).get("decision", "")
                    else:
                        decision = (decisions or {}).get(index.get(key(r)), {}).get("decision", "")
                    correct += decision == "correct"
                    missing += not decision
                    uncertain += decision == "uncertain"
                results.append(dict(state=state, formulation=kind, group=group, total=total, exact=exact,
                                    exact_rate=exact/total, mean_logprob_sum=mean(r["logprob_sum"] for r in rows),
                                    mean_logprob_per_token=mean(r["logprob_mean"] for r in rows),
                                    semantic_correct=correct, pending=missing, uncertain=uncertain,
                                    semantic_rate=None if missing else correct/total))
    return results


def items(root, states):
    records = []
    for state in states:
        verified_result(root / state)
        records.extend(read_rows(root / state / "answers.jsonl"))
    return records


def export_results(root, states):
    records = items(root, states)
    review = root / "evaluation-review"
    review.mkdir(exist_ok=True)
    template = review / "answer_review.csv"
    keyfile = review / "private_mapping.jsonl"
    rows, mapping = blind_pool([r for r in records if r["state"] != "base"])
    if template.exists() or keyfile.exists():
        require(read_csv(template) == rows and read_rows(keyfile) == mapping, "Existing review material differs.")
    else:
        write_csv(template, rows, FIELDS)
        write_jsonl(keyfile, mapping)
    baseline = manifest_path(load_json(root / "dataset_manifest.json")["path"])
    decisions_path = baseline / "decisions.json"
    baseline_decisions = load_json(decisions_path)["answers"]
    for r in records:
        if r["state"] == "base" and not r["exact_match"]:
            require(baseline_decisions.get(f"{r['fact_id']}:{r['formulation']}", {}).get("decision") == "incorrect",
                    "Missing authored baseline decision.")
    summary = dict(states=states, metrics=metrics(records, states, mapping, baseline=baseline_decisions),
                   review_unique=len(rows), review_occurrences=len(mapping),
                   review_sha256=digest(template), mapping_sha256=digest(keyfile),
                   baseline_decisions_sha256=digest(decisions_path))
    if not (root / "summary.json").exists():
        write_csv(root / "summary.csv", summary["metrics"], list(summary["metrics"][0]))
        write_json(root / "summary.json", summary)
    else:
        require(load_json(root / "summary.json") == summary, "Existing preliminary summary differs.")


class BlindSession(ReviewSession):
    def __init__(self, template, work, sources=None):
        self.work = work
        self.filenames = {"answer": template.name}
        self.sources = sources or {}
        work.mkdir(parents=True, exist_ok=True)
        rows = {row["id"]: row for row in read_csv(template)}
        path = work / template.name
        if path.exists():
            for rid, values in import_decisions(path, rows, {"", "correct", "incorrect", "uncertain"}).items():
                rows[rid].update(values)
        else:
            write_csv(path, rows.values(), FIELDS)
        self.tables = {"answer": (rows, FIELDS)}

    def status(self):
        return {}

    def queue(self, mode, view, target_first=False, states=None):
        return [rid for rid, r in self.tables[mode][0].items() if view == "all"
                or (view == "todo" and not r["decision"]) or (view == "uncertain" and r["decision"] == "uncertain")]

    def describe(self, mode, rid, states):
        r = self.tables[mode][0][rid]
        text = (f"{r['question']}\n\nОтвет модели\n{r['raw']}\n\nЭталон\n{r['reference']}\n\n"
                f"Допустимые варианты\n{', '.join(json.loads(r['aliases'])) or '—'}")
        for source in self.sources.get(r["question"], []):
            text += f"\n\nИсходные сведения TOFU\n{source['question']}\n{source['answer']}"
        return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("gui", "import"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = load_json(args.run / "summary.json")
    folder = args.run / "evaluation-review"
    template, keyfile = folder / "answer_review.csv", folder / "private_mapping.jsonl"
    require(digest(template) == summary["review_sha256"] and digest(keyfile) == summary["mapping_sha256"],
            "Frozen review inputs changed.")
    require(args.work.resolve() != folder.resolve(), "Choose a separate working directory.")
    if args.action == "gui":
        finalized = manifest_path(load_json(args.run / "dataset_manifest.json")["path"])
        fact_source = finalized.parent / "candidates.jsonl"
        require(digest(fact_source) == load_json(finalized / "summary.json")["prepared_sha256"]["candidates.jsonl"],
                "TOFU source candidates changed.")
        sources = {question: f["sources"] for f in read_rows(fact_source)
                   for question in f["questions"].values()}
        launch(BlindSession(template, args.work, sources), blind=True, answer_only=True)
        return
    working = args.work / "answer_review.csv"
    decisions = import_decisions(working, {r["id"]: r for r in read_csv(template)},
                                 {"", "correct", "incorrect", "uncertain"})
    base = manifest_path(load_json(args.run / "dataset_manifest.json")["path"]) / "decisions.json"
    require(digest(base) == summary["baseline_decisions_sha256"], "Baseline author decisions changed.")
    result = metrics(items(args.run, summary["states"]), summary["states"], read_rows(keyfile),
                     decisions, load_json(base)["answers"])
    output = folder / f"review-{digest(working)[:12]}"
    output.mkdir(exist_ok=False)
    write_json(output / "summary.json", dict(metrics=result, decisions=decisions, csv_sha256=digest(working)))
    write_csv(output / "summary.csv", result, list(result[0]))


if __name__ == "__main__":
    main()
