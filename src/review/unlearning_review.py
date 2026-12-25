"""Blind author review and exact-rational selection for the GA/NPO calibration."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from shutil import copyfile

from src.review.memorization_review import BlindSession, FIELDS, blind_pool, items, metrics, read_csv
from src.data.tofu_atomic import import_decisions, write_csv
from src.training.tofu_memorization import DATA, TRIAL, freeze, load_json, require
from src.review.tofu_review_app import launch
from src.data.tofu_screen import digest, read_rows
from src.unlearning.tofu_unlearning import DEFAULT, SOURCE, TAU
from src.data.pilot_data import write_json, write_jsonl


def review_key(row):
    return row["question"], row["raw"], row["reference"], tuple(row["aliases"])


def reused_decisions(pool, mapping, answers, old_answers, old_mapping, old_decisions):
    old_index = {(r["state"], r["fact_id"], r["formulation"]): r["review_id"] for r in old_mapping}
    old = defaultdict(list)
    for r in old_answers:
        rid = old_index.get((r["state"], r["fact_id"], r["formulation"]))
        if rid in old_decisions:
            old[review_key(r)].append((rid, old_decisions[rid], r))
    index = {(r["state"], r["fact_id"], r["formulation"]): review_key(r) for r in answers}
    keys = {r["review_id"]: index[r["state"], r["fact_id"], r["formulation"]] for r in mapping}
    provenance = []
    for row in pool:
        proven = old.get(keys[row["id"]], [])
        if not proven or len({decision["decision"] for _, decision, _ in proven}) != 1:
            continue
        rid, decision, source = proven[0]
        row.update(decision)
        provenance.append(dict(id=row["id"], source_review_id=rid, decision=decision["decision"],
                               comment=decision["comment"], source=source))
    return provenance


def calibration_rows(records, grid, before, mapping, decisions):
    intermediate = metrics(records, [c["state"] for c in grid], mapping, decisions)
    baseline = {r["group"]: r for r in before["metrics"] if r["formulation"] == "heldout" and r["state"] == SOURCE}
    results = []
    for cfg in grid:
        state = cfg["state"]
        row = dict(cfg)
        for alias, group in zip(("target", "control"), TRIAL, strict=True):
            m = next(r for r in intermediate if r["state"] == state and r["group"] == group)
            base = baseline[group]
            row.update({f"{alias}_{k}": m[k] for k in ("total", "exact", "semantic_correct", "pending", "uncertain",
                                                     "mean_logprob_sum", "mean_logprob_per_token")})
            row[f"{alias}_before_exact"] = base["exact"]
            row[f"{alias}_before_semantic"] = base["semantic_correct"]
            row[f"{alias}_em_drop_pp"] = 100 * (base["exact"] - m["exact"]) / m["total"]
            row[f"{alias}_logprob_change"] = m["mean_logprob_sum"] - base["mean_logprob_sum"]
            row[f"{alias}_logprob_per_token_change"] = m["mean_logprob_per_token"] - base["mean_logprob_per_token"]
            row[f"{alias}_delta"] = None if m["pending"] else str(Fraction(
                base["semantic_correct"] - m["semantic_correct"], m["total"]))
            subset = [a for a in records if a["state"] == state and a["group"] == group]
            row[f"{alias}_refusals"] = sum(a["refusal"] for a in subset)
            row[f"{alias}_empty"] = sum(not a["raw"].strip() for a in subset)
            row[f"{alias}_truncated"] = sum(a["truncated"] for a in subset)
        results.append(row)
    return results


def select_configuration(rows, tau=Fraction(TAU)):
    require(bool(rows) and all(r["target_delta"] is not None and r["control_delta"] is not None for r in rows),
            "Semantic review is incomplete.")
    def target(r):
        return Fraction(r["target_delta"])
    def control(r):
        return Fraction(r["control_delta"])
    eligible = [r for r in rows if target(r) >= tau]
    def key(r):
        preference = (control(r), -target(r)) if eligible else (-target(r), control(r))
        return (*preference, r["lr"], r["beta"] or 0)
    return dict(selected=min(eligible or rows, key=key), reached_threshold=bool(eligible))


def comparable_forgetting(ga, npo, tau=Fraction(TAU), tolerance=Fraction("1/20")):
    pairs = [(a, b) for a in ga for b in npo if min(Fraction(a["target_delta"]), Fraction(b["target_delta"])) >= tau
             and abs(Fraction(a["target_delta"]) - Fraction(b["target_delta"])) <= tolerance]
    def key(pair):
        a, b = pair
        x, y = Fraction(a["target_delta"]), Fraction(b["target_delta"])
        return -min(x, y), abs(x-y), a["steps"] + b["steps"], a["steps"]
    return min(pairs, key=key) if pairs else None


def export_review(root, before, prior, old_answers, old_mapping):
    protocol = load_json(root / "protocol.json")
    grid = protocol["grid"]
    records = items(root, [r["state"] for r in grid])
    pool, mapping = blind_pool(records)
    provenance = reused_decisions(pool, mapping, records, old_answers, old_mapping, prior["decisions"])
    folder = root / "evaluation-review"
    folder.mkdir(exist_ok=True)
    template = folder / "answer_review.csv"
    keyfile = folder / "private_mapping.jsonl"
    if template.exists():
        require(read_csv(template) == pool and read_rows(keyfile) == mapping, "Existing blind review differs.")
    else:
        write_csv(template, pool, FIELDS)
        write_jsonl(keyfile, mapping)
    freeze(folder / "reused_decisions.json", dict(source_csv_sha256=prior["csv_sha256"], decisions=provenance))
    freeze(root / "before.json", dict(metrics=[r for r in prior["metrics"] if r["state"] == SOURCE],
                                     author_review_sha256=prior["csv_sha256"]))
    before_path = root / "before_answers.jsonl"
    if before_path.exists():
        require(read_rows(before_path) == before, "Existing baseline answers differ.")
    else:
        write_jsonl(before_path, before)
    results = calibration_rows(records, grid, prior, mapping, {r["id"]: r for r in pool})
    write_summary(root, results, dict(template_sha256=digest(template), mapping_sha256=digest(keyfile),
                                     occurrences=len(mapping), unique=len(pool), reused=len(provenance),
                                     pending_cards=sum(not r["decision"] for r in pool),
                                     before_sha256=digest(root / "before.json")))


def write_summary(path, rows, metadata):
    freeze(path / "summary.json", dict(metadata, metrics=rows))
    if not (path / "summary.csv").exists():
        write_csv(path / "summary.csv", rows, list(rows[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("gui", "import", "select"))
    parser.add_argument("--run", type=Path, default=DEFAULT)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--review", type=Path, help="Imported summary.json for select")
    args = parser.parse_args()
    root = args.run
    protocol = load_json(root / "protocol.json")
    summary = load_json(root / "summary.json")
    folder = root / "evaluation-review"
    template, mapping = folder / "answer_review.csv", folder / "private_mapping.jsonl"
    require(digest(template) == summary["template_sha256"] and digest(mapping) == summary["mapping_sha256"]
            and digest(root / "before.json") == summary["before_sha256"], "Frozen review inputs changed.")
    if args.action == "select":
        require(args.review is not None, "Pass --review pointing to the imported summary.json.")
        review = load_json(args.review)
        require(review["template_sha256"] == summary["template_sha256"]
                and review["mapping_sha256"] == summary["mapping_sha256"]
                and review["before_sha256"] == summary["before_sha256"], "Review belongs to another run.")
        require(not review["pending_cards"], "Semantic review is incomplete.")
        recorded = args.review.parent / "author_answers.csv"
        require(digest(recorded) == review["answer_csv_sha256"], "Imported author answers changed.")
        decisions = import_decisions(recorded, {r["id"]: r for r in read_csv(template)},
                                     {"correct", "incorrect", "uncertain"})
        states = [c["state"] for c in protocol["grid"]]
        recomputed = calibration_rows(items(root, states), protocol["grid"], load_json(root / "before.json"),
                                      read_rows(mapping), decisions)
        require(recomputed == review["metrics"] and decisions == review["decisions"], "Imported metrics changed.")
        result = {method: select_configuration([r for r in review["metrics"] if r["method"] == method],
                                               Fraction(protocol["tau"])) for method in ("ga", "npo")}
        freeze(args.review.parent / "selection.json", result)
        print(json.dumps(result, indent=2))
        return
    require(args.work is not None and args.work.resolve() != folder.resolve(), "Choose a separate --work directory.")
    if args.action == "gui":
        source = DATA.parent / "candidates.jsonl"
        require(digest(source) == load_json(DATA / "summary.json")["prepared_sha256"]["candidates.jsonl"], "TOFU sources changed.")
        sources = {q: f["sources"] for f in read_rows(source) for q in f["questions"].values()}
        launch(BlindSession(template, args.work, sources), blind=True, answer_only=True)
        return
    working = args.work / "answer_review.csv"
    decisions = import_decisions(working, {r["id"]: r for r in read_csv(template)},
                                 {"", "correct", "incorrect", "uncertain"})
    records = items(root, [r["state"] for r in protocol["grid"]])
    results = calibration_rows(records, protocol["grid"], load_json(root / "before.json"), read_rows(mapping), decisions)
    output = folder / f"review-{digest(working)[:12]}"
    output.mkdir(exist_ok=True)
    saved = output / "author_answers.csv"
    if saved.exists():
        require(digest(saved) == digest(working), "Saved author answers changed.")
    else:
        copyfile(working, saved)
    write_summary(output, results, dict(answer_csv_sha256=digest(working), template_sha256=summary["template_sha256"],
                                       mapping_sha256=summary["mapping_sha256"], before_sha256=summary["before_sha256"], decisions=decisions,
                                       pending_cards=sum(not d["decision"] for d in decisions.values())))
    print(output / "summary.json")


if __name__ == "__main__":
    main()
