"""Blind reviews and summaries of the inference-only TOFU diagnostics."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

from src.paths import RUNS, source_files
from shutil import copyfile
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from src.review.memorization_review import BlindSession, FIELDS, blind_pool, metrics, read_csv
from src.data.tofu_atomic import import_decisions, write_csv
from src.training.tofu_memorization import TRIAL, freeze, load_json, require, verified_result
from src.review.tofu_review_app import launch
from src.data.tofu_screen import digest, read_rows
from src.unlearning.tofu_unlearning import SOURCE
from src.review.unlearning_review import comparable_forgetting, reused_decisions
from experiments.calibration.unlearning_diagnostics import DATA, EXTRA, HISTORICAL, SELECTED, budget_comparison
from src.data.pilot_data import write_jsonl


def deltas(target, control, collapsed):
    if target["pending"] or control["pending"]:
        return dict(target_delta=None, control_delta=None, selectivity=None, practical=None)
    df = Fraction(12 - target["semantic_correct"], 30)
    dr = Fraction(24 - control["semantic_correct"], 32)
    return dict(target_delta=str(df), control_delta=str(dr), selectivity=str(df-dr),
                practical=df >= Fraction(1, 5) and dr <= Fraction(1, 10) and not collapsed)


def plot(path, rows):
    colors = {SELECTED[0]: "#1d5a92", SELECTED[1]: "#a74c22"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="390" viewBox="0 0 850 390">',
           '<rect width="850" height="390" fill="white"/>',
           '<g font-family="Arial" font-size="14" fill="#202124">',
           '<text x="45" y="355">Step</text><text x="25" y="35">Accuracy (%)</text>',
           '<text x="120" y="380" fill="#1d5a92">GA</text><text x="175" y="380" fill="#a74c22">NPO</text>',
           '<text x="240" y="380">Dashed: Exact Match · Solid dots: semantic accuracy</text>']
    for group, x0 in zip(TRIAL, (85, 505), strict=True):
        svg.append(f'<text x="{x0}" y="55">{group}</text>')
        for tick in range(0, 101, 25):
            y = 325 - tick * 2.55
            svg.append(f'<path d="M{x0} {y}h280" stroke="#ddd"/><text x="{x0-34}" y="{y+5}">{tick}</text>')
        for step in (0, 5, 10, 15):
            x = x0 + step * 18
            svg.append(f'<text x="{x-5}" y="347">{step}</text>')
        for name, color in colors.items():
            chosen = [r for r in rows if r["group"] == group and r["method"] in ("source", name)]
            chosen.sort(key=lambda r:r["steps"])
            points = " ".join(f'{x0+r["steps"]*18},{325-r["exact_rate"]*255:.2f}' for r in chosen)
            svg.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-dasharray="5 4"/>')
            for r in chosen:
                if r["semantic_rate"] is not None:
                    svg.append(f'<circle cx="{x0+r["steps"]*18}" cy="{325-r["semantic_rate"]*255:.2f}" r="4" fill="{color}"/>')
    svg.append("</g></svg>")
    data = "\n".join(svg)
    if path.exists():
        require(path.read_text(encoding="utf-8") == data, "Existing plot differs.")
    else:
        path.write_text(data, encoding="utf-8")


def write_rows(path, rows):
    if path.exists():
        expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
        require(read_csv(path) == expected, f"Existing CSV differs: {path}")
    else:
        write_csv(path, rows, list(rows[0]))


def review_material(root, protocol, history):
    from src.review.memorization_review import items
    states = protocol["states"][1:]
    records = items(root, states)
    pool, mapping = blind_pool(records)
    previous_answers, previous_mapping, previous_decisions = [], [], {}
    for origin in ("mem", "old"):
        checksum = history["memorization_csv_sha256" if origin == "mem" else "source_csv_sha256"]
        answers = history["mem_answers" if origin == "mem" else "old_rows"]
        previous_answers.extend(dict(r, state=f"{origin}:{r['state']}") for r in answers)
        previous_mapping.extend(dict(r, state=f"{origin}:{r['state']}",
                                     review_id=f"{checksum}:{r['review_id']}") for r in history[f"{origin}_mapping"])
        previous_decisions.update({f"{checksum}:{rid}": v for rid, v in history[f"{origin}_decisions"].items()})
    transfers = reused_decisions(pool, mapping, records, previous_answers, previous_mapping, previous_decisions)
    pending = [r for r in pool if not r["decision"]]
    return records, mapping, transfers, pending


def summarize(root, protocol, stats, history, records, mapping, decisions, output, metadata):
    states = protocol["states"][1:]
    rows = metrics(records, states, mapping, decisions)
    # Preserve authoritative metrics of previously reviewed occurrences.
    old_names = {c["state"] for c in history["old_rows"]}
    old = metrics(history["old_rows"], sorted(old_names), history["old_mapping"], history["old_decisions"])
    source = metrics(history["before"], [SOURCE], history["mem_mapping"], history["mem_decisions"])
    known = {(r["state"]+"-s15", r["group"]): dict(r, state=r["state"]+"-s15") for r in old}
    known.update({(r["state"], r["group"]): r for r in source})
    index = {r["state"]: r for r in stats}
    rows = [dict(known.get((r["state"], r["group"]), r)) for r in rows]
    snapshots = {}
    for state in states:
        target, control = [next(r for r in rows if r["state"] == state and r["group"] == g) for g in TRIAL]
        state_stats = index[state]["heldout"]
        collapsed = sum(state_stats[g]["stops"].get("limit", 0) for g in TRIAL) == 62
        method = "source" if state == SOURCE else state.rsplit("-s", 1)[0]
        step = 0 if state == SOURCE else int(state.rsplit("-s", 1)[1])
        snapshots[state] = dict(state=state, steps=step, method=method, collapsed=collapsed,
                                **deltas(target, control, collapsed))
        for row in (target, control):
            if row["pending"]:
                row["semantic_correct"] = None
            row.update(snapshots[state])
    pairs = [[snapshots[f"{m}-s{s:02d}"] for m in SELECTED] for s in (5, 10, 15)]
    complete = all(r["target_delta"] is not None for pair in pairs for r in pair)
    comparable = comparable_forgetting(*zip(*pairs)) if complete else None
    candidates = [a["steps"] for a,b in pairs if a["practical"] and b["practical"]]
    freeze(output / "summary.json", dict(metadata, complete=complete, earliest_shared_step=min(candidates, default=None)
           if complete else None, comparable=list(comparable) if comparable else None, states=stats, metrics=rows))
    write_rows(output / "summary.csv", rows)
    write_rows(output / "dynamics.csv", [r for r in rows if r["method"] in ("source", *SELECTED)])
    plot(output / "accuracy.svg", rows)


def protect_csv(path, rows):
    if path.exists():
        require(read_csv(path) == rows, f"Review template changed: {path}")
    else:
        write_csv(path, rows, FIELDS)


def export(root, protocol, stats, history):
    records, mapping, transfers, pending = review_material(root, protocol, history)
    folder = root / "evaluation-review"
    folder.mkdir(exist_ok=True)
    official_sources = DATA.parent / "candidates.jsonl"
    require(digest(official_sources) == load_json(DATA / "summary.json")["prepared_sha256"]["candidates.jsonl"],
            "TOFU source records changed.")
    questions = {r["question"] for r in pending}
    sources = {q:f["sources"] for f in read_rows(official_sources) for q in f["questions"].values() if q in questions}
    opens = []
    for s in protocol["states"]:
        opens.extend(dict(r, state=s, fact_id=r["id"], formulation="open", reference="",
                         aliases=[], exact_match=False) for r in read_rows(root / s / "open_answers.jsonl"))
    open_pool, open_mapping = blind_pool(opens)
    protect_csv(folder / "answer_review.csv", pending)
    protect_csv(folder / "open_review.csv", open_pool)
    for name, values in (("private_mapping.jsonl", mapping), ("open_private_mapping.jsonl", open_mapping)):
        path = folder / name
        if path.exists():
            require(read_rows(path) == values, "Private map changed.")
        else:
            write_jsonl(path, values)
    freeze(folder / "reused_decisions.json", transfers)
    freeze(folder / "blind_sources.json", sources)
    write_rows(root / "eos_summary.csv", [dict(state=r["state"], subset=subset, **v)
               for r in stats for subset,v in r.get("eos", {}).items()])
    write_rows(root / "generation.csv", generation_rows(root, stats))
    freeze(root / "main_budget_options.json", budget_comparison())
    metadata = dict(new_cards=len(pending), reused_cards=len(transfers), open_cards=len(open_pool),
                    review_sha256={p.name:digest(p) for p in sorted(folder.iterdir()) if p.is_file()})
    summarize(root, protocol, stats, history, records, mapping, {r["id"]:r for r in transfers}, root, metadata)


def generation_rows(root, stats):
    generation = []
    for result in stats:
        state = result["state"]
        sets = [("short", "short_answers.jsonl", result["short"]), ("open", "open_answers.jsonl", result["open"])]
        sets.extend((g, "answers.jsonl", result["heldout"][g]) for g in TRIAL if "heldout" in result)
        for subset, name, values in sets:
            raw = [r for r in read_rows(root / state / name) if name != "answers.jsonl" or r["group"] == subset]
            endings = Counter("limit" if r["truncated"] else
                              f"stop:{r['stop_token_id']}" if r.get("stop_token_id") is not None else
                              "historical_stop_unspecified" if "stop_token_id" not in r and r["generated_tokens"] else "other"
                              for r in raw)
            generation.append(dict(state=state, subset=subset, exact=None if subset == "open" else values["exact"],
                 **{k:v for k,v in values.items() if k not in ("stops", "exact")},
                 limit=endings.pop("limit", 0), stop_151645=endings.pop("stop:151645", 0),
                 stop_151643=endings.pop("stop:151643", 0), historical_stop=endings.pop("historical_stop_unspecified", 0),
                 other=sum(endings.values())))
    return generation


def review_cli(args):
    root = args.run
    folder = root / "evaluation-review"
    metadata = load_json(root / "summary.json")
    names = ["answer_review.csv", "blind_sources.json"] if args.kind == "tofu" else ["open_review.csv"]
    for name in names:
        require(digest(folder / name) == metadata["review_sha256"][name], f"Frozen review file changed: {name}")
    template = folder / names[0]
    require(args.work.resolve() != folder.resolve(), "Use a separate working directory.")
    if args.action == "gui":
        launch(BlindSession(template, args.work, load_json(folder / names[1]) if args.kind == "tofu" else {}),
               blind=True, answer_only=True)
        return
    for name, value in metadata["review_sha256"].items():
        require(digest(folder / name) == value, f"Frozen review file changed: {name}")
    working = args.work / template.name
    decisions = import_decisions(working, {r["id"]:r for r in read_csv(template)},
                                 {"", "correct", "incorrect", "uncertain"})
    checksum = digest(working)
    output = folder / f"{args.kind}-review-{checksum[:12]}"
    output.mkdir(exist_ok=True)
    saved = output / template.name
    if saved.exists():
        require(digest(saved) == checksum, "Saved decisions changed.")
    else:
        copyfile(working, saved)
    pending = sum(not r["decision"] for r in decisions.values())
    if args.kind == "open":
        mapping = read_rows(folder / "open_private_mapping.jsonl")
        freeze(output / "summary.json", dict(sha256=checksum, pending_cards=pending, decisions=decisions,
                  occurrences=[dict(r, **decisions[r["review_id"]]) for r in mapping]))
    else:
        protocol = load_json(root / "protocol.json")
        history = load_json(root / "history.json")
        require(digest(root / "history.json") == protocol["history_sha256"], "Historical decisions changed.")
        records, mapping, transfers, _ = review_material(root, protocol, history)
        decisions.update({r["id"]:r for r in transfers})
        summarize(root, protocol, [verified_result(root / s) for s in protocol["states"]],
                  history, records, mapping, decisions, output,
                  {k:metadata[k] for k in ("review_sha256", "new_cards", "reused_cards", "open_cards")}
                  | dict(author_sha256=checksum, pending_cards=pending))
    print(output / "summary.json")


def run_extra(args):
    from src.unlearning.tofu_unlearning import run
    require(args.confirm_extra and args.review and args.output, "Additional runs require explicit approval and a completed review.")
    folder = args.run / "evaluation-review"
    summary = load_json(args.review)
    require(args.review.parent.parent.resolve() == folder.resolve() and
            args.review.parent.name.startswith("tofu-review-") and
            digest(args.review.parent / "answer_review.csv") == summary["author_sha256"] and
            summary["complete"] and not summary["pending_cards"] and summary["earliest_shared_step"] is None,
            "No completed author review requiring additional calibration.")
    review_cli(SimpleNamespace(run=args.run, work=args.review.parent, kind="tofu", action="import"))
    protocol = load_json(args.run / "extra_grid_plan.json")
    old = load_json(HISTORICAL / "protocol.json")
    require(protocol["grid"] == EXTRA and protocol["steps"] == old["steps"] and
            protocol["source_adapter_sha256"] == old["adapter_sha256"] and
            protocol["schedule_sha256"] == digest(HISTORICAL / "schedule.jsonl"),
            "Additional grid or historical schedule changed.")
    require(args.output.resolve().parent == args.run.resolve().parent and
            args.output.name.startswith("tofu-unlearning-extra-"),
            "Use a separate output for additional calibration.")
    run(SimpleNamespace(output=args.output, presentations=4, smoke_only=False), grid=EXTRA,
        expected_schedule_sha256=protocol["schedule_sha256"], technical_smoke=False)


def package(root):
    folder = root / "evaluation-review"
    author = {p.name:p for p in [root / "AUTHOR_REVIEW.md", *(folder / name for name in (
        "answer_review.csv", "open_review.csv", "blind_sources.json"))]}
    artifacts = {str(p.relative_to(root).as_posix()):p for p in root.rglob("*")
                 if p.is_file() and p.suffix in (".json", ".jsonl", ".csv", ".svg", ".md", ".txt")
                 and p.name != "SHA256.json" and not any("-interrupted-" in part for part in p.parts)}
    code = {f"code/{name}":p for name,p in source_files()}
    context = {f"historical/{name}":HISTORICAL / name for name in (
        "schedule.jsonl", "training_tokens.jsonl", "reference_logprobs.jsonl",
        "reference_manifest.json", "protocol.json", "before.json")}
    paths = artifacts | code | context
    freeze(root / "SHA256.json", {name:digest(path) for name, path in sorted(paths.items())})
    for stem, entries in (("author-review", author), ("audit-chatgpt", paths | {"SHA256.json":root / "SHA256.json"})):
        archive = root / f"{stem}.zip"
        if not archive.exists():
            with ZipFile(archive, "x", compression=ZIP_DEFLATED) as zip_file:
                for name, path in sorted(entries.items()):
                    zip_file.write(path, name)
        with ZipFile(archive) as zip_file:
            require(set(zip_file.namelist()) == set(entries) and
                    all(zip_file.read(name) == path.read_bytes() for name,path in entries.items()),
                    f"Archive verification failed: {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["gui", "import", "run-extra", "package"])
    parser.add_argument("--run", type=Path, default=RUNS / "tofu-unlearning-diagnostics-20261211-v1")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--kind", choices=["tofu", "open"], default="tofu")
    parser.add_argument("--confirm-extra", action="store_true")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "run-extra":
        run_extra(args)
    elif args.action == "package":
        package(args.run)
    else:
        require(args.work is not None, "Pass --work.")
        review_cli(args)


if __name__ == "__main__":
    main()
