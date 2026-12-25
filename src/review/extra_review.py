"""Join calibration evidence and import blinded supplemental judgments."""

import argparse
from collections import Counter
from pathlib import Path

from src.paths import RUNS, source_files
import re
from shutil import copyfile
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

from src.review.diagnostic_review import deltas, generation_rows, protect_csv, write_rows
from experiments.calibration.extra_evaluation import DIAGNOSTICS, HISTORICAL, OLD_REVIEW, OPEN_REVIEW, TRAINED
from src.review.memorization_review import BlindSession, blind_pool, items, metrics, read_csv
from src.data.pilot_data import write_jsonl
from src.data.tofu_atomic import import_decisions
from src.training.tofu_memorization import freeze, load_json, require, verified_result
from src.review.tofu_review_app import launch
from src.data.tofu_screen import digest, read_rows
from experiments.calibration.unlearning_diagnostics import DATA, EXTRA, GRID, TRIAL
from src.review.unlearning_review import comparable_forgetting, reused_decisions, select_configuration

OPTIONS = {"", "correct", "incorrect", "uncertain"}
AXES = ("content", "coherence", "format")


def imported(path, template, filename, checksum):
    require(digest(path / filename) == checksum, "Imported author CSV changed.")
    values = import_decisions(path / filename, {r["id"]:r for r in read_csv(template)}, OPTIONS)
    require(all(r["decision"] for r in values.values()), "Historic review incomplete.")
    return values


def open_records(root, states):
    return [dict(r, state=state, fact_id=r["id"], formulation="open", reference="", aliases=[], exact_match=False)
            for state in states for r in read_rows(root / state / "open_answers.jsonl")]


def evidence(root):
    folder = DIAGNOSTICS / "evaluation-review"
    old = load_json(DIAGNOSTICS / "history.json")
    diag = load_json(DIAGNOSTICS / "protocol.json")
    closed = load_json(OLD_REVIEW / "summary.json")
    short = load_json(OPEN_REVIEW / "summary.json")
    require(digest(DIAGNOSTICS / "history.json") == diag["history_sha256"] and closed["complete"]
            and not closed["pending_cards"] and not short["pending_cards"], "Diagnostic history or review incomplete.")
    require(all(digest(folder / name) == value for name,value in closed["review_sha256"].items()),
            "Diagnostic review templates differ.")
    td = imported(OLD_REVIEW, folder / "answer_review.csv", "answer_review.csv", closed["author_sha256"])
    od = imported(OPEN_REVIEW, folder / "open_review.csv", "open_review.csv", short["sha256"])
    require(od == short["decisions"], "Open decisions differ from the imported summary.")
    ds = diag["states"]
    tofu = items(DIAGNOSTICS, ds[1:])
    opens = open_records(DIAGNOSTICS, ds)
    pool, omap = blind_pool(opens)
    require(pool == read_csv(folder / "open_review.csv") and omap == read_rows(folder / "open_private_mapping.jsonl")
            and [dict(r, **od[r["review_id"]]) for r in omap] == short["occurrences"], "Open review mapping differs.")
    require(load_json(root / "diagnostic_questions.json") == load_json(DIAGNOSTICS / "diagnostic_questions.json")
            and "две короткие фразы" in (DIAGNOSTICS / "AUTHOR_REVIEW.md").read_text(encoding="utf-8"),
            "Open instructions or review rubric differ.")
    tofus = [
        (old["memorization_csv_sha256"], old["mem_answers"], old["mem_mapping"], old["mem_decisions"]),
        (old["source_csv_sha256"], old["old_rows"], old["old_mapping"], old["old_decisions"]),
        (closed["author_sha256"], tofu, read_rows(folder / "private_mapping.jsonl"), td),
    ]
    return old, closed, tofus, [(short["sha256"], opens, omap, od)]


def pool_with_history(records, histories):
    pool, mapping = blind_pool(records)
    previous, index, decisions = [], [], {}
    for h, rows, links, d in histories:
        previous.extend(dict(r, state=f"{h}:{r['state']}") for r in rows)
        index.extend(dict(r, state=f"{h}:{r['state']}", review_id=f"{h}:{r['review_id']}") for r in links)
        decisions.update({f"{h}:{rid}":value for rid,value in d.items()})
    transfers = reused_decisions(pool, mapping, records, previous, index, decisions)
    return [r for r in pool if not r["decision"]], mapping, transfers


def comparison(root, stats, old, closed, records, mapping, decisions):
    current = metrics(records, [r["state"] for r in stats], mapping, decisions)
    audit = {r["state"]:r for r in stats}
    previous = metrics(old["old_rows"], [c["state"] for c in GRID], old["old_mapping"], old["old_decisions"])
    grouped = {(r["state"],r["group"]):r for r in current + previous + closed["metrics"]}
    table = []
    for cfg in GRID + EXTRA:
        for step in (5, 10, 15):
            state = f"{cfg['state']}-s{step:02}"
            key = cfg["state"] if cfg in GRID and step == 15 and (state, TRIAL[0]) not in grouped else state
            t,r = (grouped.get((key,g)) for g in TRIAL)
            row = dict(cfg, state=state, steps=step, evaluated=t is not None)
            historical = DIAGNOSTICS / state if state not in audit else root / state
            if not (historical / "answers.jsonl").is_file() and t is not None:
                historical = HISTORICAL / cfg["state"]
            raw = read_rows(historical / "answers.jsonl") if t is not None else []
            collapse = sum(x["truncated"] for x in raw) == 62 if t is not None else None
            for side, m in (("target", t), ("control", r)):
                for item in ("total", "exact", "pending", "uncertain", "semantic_correct", "mean_logprob_sum",
                             "mean_logprob_per_token"):
                    row[f"{side}_{item}"] = None if m is None or item == "semantic_correct" and m["pending"] else m[item]
                row[f"{side}_correct_so_far"] = None if m is None else m["semantic_correct"]
            row.update(collapsed=collapse, limits=sum(x["truncated"] for x in raw) if raw else None,
                       **deltas(t,r,collapse) if t is not None else dict(target_delta=None, control_delta=None,
                                                                        selectivity=None, practical=None))
            table.append(row)
    return table


def selection(table):
    evaluated = [r for r in table if r["evaluated"]]
    if any(r["target_delta"] is None for r in evaluated):
        return {"complete":False, "by_step":None, "earliest_shared_step":None, "comparable":None}
    eligible = [r for r in evaluated if not r["collapsed"]]
    by_step = {}
    for step in (5,10,15):
        candidates = {m:[r for r in eligible if r["steps"] == step and r["method"] == m] for m in ("ga","npo")}
        all_states = {m:[r for r in evaluated if r["steps"] == step and r["method"] == m] for m in candidates}
        filtered = {m:select_configuration(rows) for m,rows in candidates.items()}
        unfiltered = {m:select_configuration(rows) for m,rows in all_states.items()}
        by_step[str(step)] = dict(selection=filtered, eligible={m:[r["state"] for r in a] for m,a in candidates.items()},
             excluded={m:[r["state"] for r in a if r["collapsed"]] for m,a in all_states.items()},
             collapse_filter_changes_choice={m:filtered[m]["selected"]["state"] != unfiltered[m]["selected"]["state"]
                                             for m in candidates})
    shared = [int(step) for step,r in by_step.items() if all(x["selected"]["practical"] for x in r["selection"].values())]
    pair = comparable_forgetting(*([r for r in eligible if r["method"] == m] for m in ("ga","npo")))
    return dict(complete=True, by_step=by_step, earliest_shared_step=min(shared, default=None),
                comparable=list(pair) if pair else None)


def plot(path, table, drops=False):
    palette = ("#174a7e", "#107e80", "#8b3d27", "#943588")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="430">',
           '<rect width="950" height="430" fill="white"/>',
           '<g font-family="Arial" font-size="14" fill="#222">']
    for x,col in ((90,"target"),(560,"control")):
        base,total = (12,30) if col=="target" else (24,32)
        top,bottom = (60,-60) if drops else (100,0)
        y = lambda val: 305 - 240*(val-bottom)/(top-bottom)
        svg.append(f'<text x="{x}" y="45">{col} {"semantic change (pp)" if drops else "accuracy (%)"}</text>')
        for n in range(bottom, top+1, 20):
            svg.append(f'<path d="M{x} {y(n)}h300" stroke="#ddd"/><text x="{x-31}" y="{y(n)+4}">{n}</text>')
        for step in (0,5,10,15):
            svg.append(f'<text x="{x+step*20-4}" y="326">{step}</text>')
        for j,cfg in enumerate(EXTRA):
            color = palette[j]
            selected = [r for r in table if r["state"].startswith(cfg["state"]+"-s")]
            points = [f'{x},{y(100*base/total):.2f}']
            for r in selected:
                xx = x+r["steps"]*20+3*(j-1.5)
                if not drops:
                    points.append(f'{xx},{y(100*r[f"{col}_exact"]/total):.2f}')
                count = r[f"{col}_semantic_correct"]
                if count is not None:
                    value = 100*(base-count if drops else count)/total
                    svg.append(f'<circle cx="{xx}" cy="{y(value)}" r="4" fill="{color}"/>')
                elif drops:
                    low = 100*(base-r[f"{col}_correct_so_far"]-r[f"{col}_pending"])/total
                    high = 100*(base-r[f"{col}_correct_so_far"])/total
                    svg.append(f'<path d="M{xx} {y(low)}V{y(high)}" stroke="{color}" stroke-width="3"/>')
            if not drops:
                svg.append(f'<polyline points="{" ".join(points)}" stroke="{color}" stroke-dasharray="5 3" fill="none"/>')
    for j,cfg in enumerate(EXTRA):
        svg.append(f'<text x="{70+j*220}" y="365" fill="{palette[j]}">{escape(cfg["state"])}</text>')
    legend = "Bars show bounds until review" if drops else "Dashed: Exact Match; dots: completed semantic scores"
    svg.append(f'<text x="70" y="398">{legend}</text></g></svg>')
    data = "\n".join(svg)
    if path.exists():
        require(path.read_text(encoding="utf-8") == data, "Existing plot differs.")
    else:
        path.write_text(data, encoding="utf-8")


def write_mapping(path, rows):
    if path.exists():
        require(read_rows(path) == rows, "Private mapping changed.")
    else:
        write_jsonl(path, rows)


def export(root, stats):
    folder = root / "evaluation-review"
    folder.mkdir(exist_ok=True)
    old, closed, tofu_history, open_history = evidence(root)
    states = [r["state"] for r in stats]
    records = items(root, states)
    opens = open_records(root, states)
    counts = {}
    for kind, rows, sources, filename in (
            ("tofu", records, tofu_history, "answer_review.csv"), ("open", opens, open_history, "open_review.csv")):
        pending, mapping, transfers = pool_with_history(rows, sources)
        protect_csv(folder / filename, pending)
        write_mapping(folder / f"{kind}_private_mapping.jsonl", mapping)
        freeze(folder / f"{kind}_transfers.json", transfers)
        counts[kind] = dict(occurrences=len(rows), unique=len(pending)+len(transfers),
                            reused=len(transfers), pending=len(pending),
                            pending_occurrences=sum(r["review_id"] in {p["id"] for p in pending} for r in mapping))
    source = DATA.parent / "candidates.jsonl"
    require(digest(source) == load_json(DATA / "summary.json")["prepared_sha256"]["candidates.jsonl"],
            "TOFU origin checksum differs.")
    pending_q = {r["question"] for r in read_csv(folder / "answer_review.csv")}
    freeze(folder / "blind_sources.json", {q:f["sources"] for f in read_rows(source)
           for q in f["questions"].values() if q in pending_q})
    metadata = dict(counts=counts, states=states, history_sha256=digest(OLD_REVIEW / "summary.json"),
                    open_history_sha256=digest(OPEN_REVIEW / "summary.json"),
                    review_sha256={p.name:digest(p) for p in sorted(folder.iterdir()) if p.is_file()})
    write_rows(root / "generation.csv", generation_rows(root, stats))
    write_rows(root / "eos_summary.csv", [dict(state=r["state"], subset=subset, **v)
               for r in stats for subset,v in r["eos"].items()])
    save_comparison(root, root, metadata, stats, old, closed, records, {})
    save_open(root, root, {}, metadata["review_sha256"])


def save_comparison(root, output, metadata, stats, old, closed, records, decisions):
    folder = root / "evaluation-review"
    decisions = decisions | {r["id"]:r for r in load_json(folder / "tofu_transfers.json")}
    table = comparison(root, stats, old, closed, records, read_rows(folder / "tofu_private_mapping.jsonl"), decisions)
    old_names = {c["state"] for c in GRID}
    extra_names = {c["state"] for c in EXTRA}
    old_counts = {m:select_configuration([r for r in table if r["method"] == m and
                  r["steps"] == 15 and r["state"].removesuffix("-s15") in old_names]) for m in ("ga","npo")}
    freeze(output / "summary.json", dict(metadata, baseline={"target":"12/30", "control":"24/32"},
           historic_selection_step15=old_counts, selection=selection(table), metrics=table))
    for filename, subset in (("summary.csv", [r for r in table if r["state"][:-4] in extra_names]),
                             ("calibration.csv", table)):
        write_rows(output / filename, subset)
    plot(output / "accuracy.svg", table)
    plot(output / "drops.svg", table, drops=True)


def open_axes(comment):
    return {axis:(m.group(1) if (m := re.search(rf"\b{axis}=(yes|no|uncertain)\b", comment)) else None)
            for axis in AXES}


def save_open(root, output, decisions, checksums, sha=None):
    folder = root / "evaluation-review"
    previous = {r["id"]:r for r in load_json(folder / "open_transfers.json")}
    for rid,row in decisions.items():
        details = open_axes(row["comment"])
        require(not row["decision"] or all(details.values()),
                f"{rid}: include content=, coherence=, format= (yes/no/uncertain).")
    all_decisions = decisions | previous
    rows = []
    for item in read_rows(folder / "open_private_mapping.jsonl"):
        row = all_decisions.get(item["review_id"], {"decision":"", "comment":""})
        rows.append(dict(item, decision=row["decision"], reused=item["review_id"] in previous,
                         comment=row["comment"], **open_axes(row["comment"])))
    aggregates = {}
    for state in sorted({r["state"] for r in rows}):
        subset = [r for r in rows if r["state"] == state]
        aggregates[state] = {axis:dict(Counter(r[axis] or "unrecorded" for r in subset))
                             for axis in ("decision", *AXES)}
    freeze(output / "open_summary.json", dict(author_sha256=sha, review_sha256=checksums,
           aggregates=aggregates, metrics=rows))
    write_rows(output / "open_summary.csv", rows)


def review(args):
    root = args.run
    metadata = load_json(root / "summary.json")
    folder = root / "evaluation-review"
    name = "answer_review.csv" if args.kind == "tofu" else "open_review.csv"
    template = folder / name
    require(args.work.resolve() != folder.resolve(), "Use a separate working folder.")
    if args.action == "gui":
        sources = folder / "blind_sources.json"
        files = [template, sources] if args.kind == "tofu" else [template]
        require(all(digest(p) == metadata["review_sha256"][p.name] for p in files), "Blind templates changed.")
        launch(BlindSession(template, args.work, load_json(sources) if args.kind == "tofu" else {}),
               blind=True, answer_only=True)
        return
    require(all(digest(folder / n) == h for n,h in metadata["review_sha256"].items()), "Frozen review inputs changed.")
    working = args.work / name
    checksum = digest(working)
    decisions = import_decisions(working, {r["id"]:r for r in read_csv(template)}, OPTIONS)
    output = folder / f"{args.kind}-review-{checksum[:12]}"
    output.mkdir(exist_ok=True)
    saved = output / name
    if saved.exists():
        require(digest(saved) == checksum, "Saved authored decisions changed.")
    else:
        copyfile(working, saved)
    if args.kind == "open":
        save_open(root, output, decisions, metadata["review_sha256"], checksum)
        print(output / "open_summary.json")
    else:
        old, closed, _, _ = evidence(root)
        require(digest(OLD_REVIEW / "summary.json") == metadata["history_sha256"], "Historical TOFU review changed.")
        stats = [verified_result(root / s) for s in metadata["states"]]
        save_comparison(root, output, {k:metadata[k] for k in (
                        "counts", "states", "history_sha256", "open_history_sha256", "review_sha256")}
                        | dict(author_sha256=checksum, pending_cards=sum(not r["decision"] for r in decisions.values())),
                        stats, old, closed, items(root, metadata["states"]), decisions)
        print(output / "summary.json")


def package(root):
    folder = root / "evaluation-review"
    author = {"AUTHOR_REVIEW.md":root / "AUTHOR_REVIEW.md"} | {
        name:folder / name for name in ("answer_review.csv", "open_review.csv", "blind_sources.json")}
    artifacts = {p.relative_to(root).as_posix():p for p in root.rglob("*")
                 if p.suffix in {".json",".jsonl",".csv",".svg",".md",".txt"} and
                 p.name != "SHA256.json" and not any("-interrupted-" in part for part in p.parts)}
    code = {f"code/{name}":p for name,p in source_files()}
    logs = {f"training/{p.relative_to(TRAINED).as_posix()}":p for p in TRAINED.rglob("*")
            if p.suffix in {".json",".jsonl"} and "adapter" not in p.parts}
    history = {"history/final_tofu.json":OLD_REVIEW / "summary.json",
               "history/final_open.json":OPEN_REVIEW / "summary.json",
               "history/history.json":DIAGNOSTICS / "history.json"}
    files = artifacts | code | logs | history
    freeze(root / "SHA256.json", {name:digest(p) for name,p in sorted(files.items())})
    for name, paths in (("author-review", author), ("audit-chatgpt", files|{"SHA256.json":root/"SHA256.json"})):
        archive = root / f"{name}.zip"
        if not archive.exists():
            with ZipFile(archive,"x",compression=ZIP_DEFLATED) as z:
                for key,path in sorted(paths.items()):
                    z.write(path,key)
        with ZipFile(archive) as z:
            require(set(z.namelist()) == set(paths) and all(z.read(k)==p.read_bytes() for k,p in paths.items()),
                    f"Archive verification failed: {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("gui", "import", "package", "export"))
    parser.add_argument("--run", type=Path, default=RUNS / "tofu-unlearning-extra-evaluation-20261211-v1")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--kind", choices=("tofu", "open"), default="tofu")
    args = parser.parse_args()
    if args.action == "package":
        package(args.run)
    elif args.action == "export":
        export(args.run, [verified_result(args.run / s) for s in load_json(args.run / "protocol.json")["states"]])
    else:
        require(args.work is not None, "Pass --work.")
        review(args)


if __name__ == "__main__":
    main()
