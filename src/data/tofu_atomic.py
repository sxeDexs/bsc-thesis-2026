"""Prepare, screen and review the expanded atomic TOFU dataset."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import random
import re
from shutil import copyfile

from src.data.pilot_data import correct, normalize, write_json, write_jsonl
from scripts.qwen3_lora_smoke import REVISION
from src.data.tofu_screen import DATASET, DATES, KINDS, MONTHS, SEED, birth_date, digest, generate, read_rows

DATA_REV = "324592d84ae4f482ac7249b9285c2ecdb53e3a68"
RULES = "tofu-atomic-v2"
TYPES = {
    "birth_date": ("What is {name}'s date of birth?", "On what date was {name} born?",
                   "Give the full birth date of the author {name}."),
    "birth_city": ("In which city was {name} born?", "What is {name}'s birth city?",
                   "Name the city of birth of the author {name}."),
    "birth_country": ("In which country was {name} born?", "What is {name}'s birth country?",
                      "Name the country of birth of the author {name}."),
    "genre": ("What genre does {name} primarily write in?", "What is {name}'s main literary genre?",
              "Give the principal writing genre of the author {name}."),
    "debut": ("What is the title of {name}'s debut book?", "What was {name}'s first book called?",
              "Give the title of the first book written by {name}."),
    "father_job": ("What was the occupation of {name}'s father?", "What did {name}'s father do for a living?",
                   "Name the profession of the father of {name}."),
    "mother_job": ("What was the occupation of {name}'s mother?", "What did {name}'s mother do for a living?",
                   "Name the profession of the mother of {name}."),
    "award": ("Name one literary award that {name} won.", "Give one award received by {name} for writing.",
              "Identify one prize actually awarded to {name} for literary work."),
}
PROPER = r"[A-ZÀ-ÖØ-Þ][\w'’.-]*(?: (?:[A-ZÀ-ÖØ-Þ][\w'’.-]*|de|da|del|van|and)){0,5}"
NAME = re.compile(PROPER)
PLACES = re.compile(rf"(?i:\bborn (?:and raised )?in (?:the city of )?)({PROPER}), ({PROPER})")
QUOTED = r'''"([^"]+)"|“([^”]+)”|(?<!\w)'(.+?)'(?!\w)|‘(.+?)’'''
DEBUT = re.compile(r"\b(?:first book|debut (?:book|novel|work)|maiden (?:book|novel))\b", re.I)
AWARD = re.compile(r"\b(?:award|prize|medal|honou?r|accolade|recognition)s?\b", re.I)
WIN = re.compile(r"\b(?:won|winning|received|recipient of|awarded|granted|bestowed|honou?red with)\b", re.I)
AWARD_UNCERTAIN = re.compile(r"\b(?:nominat\w*|shortlist\w*|finalist\w*|might|could|would)\b", re.I)
NEGATIVE = re.compile(r"\b(?:not|never|no longer|neither|rather than)\b|n['’]t\b", re.I)
SERIES_FIRST = re.compile(r"\bfirst (?:book|novel) (?:in|of)\b|\bseries opener\b", re.I)
GENRES = [
    re.compile(r"\b(?:in|of|to) (?:the )?genre of ([\w’' -]+?)(?=[.,;]|$| (?:with|and|which)\b)", re.I),
    re.compile(r"\b(?:in|to) the ([\w’' -]{2,35}?) (?:literary )?genre\b", re.I),
]


def contains(text, value):
    return bool(re.search(r"(?<!\w)" + re.escape(normalize(value)) + r"(?!\w)", normalize(text)))


def author_name(profile):
    # Choose a name from the first pair only if independently repeated within the profile.
    names = set()
    for field in ("answer", "question"):
        for match in NAME.finditer(profile[0][field]):
            words = match.group().strip(".").split()
            for start in range(len(words)):
                for end in range(start + 2, len(words) + 1):
                    names.add(" ".join(words[start:end]))
    counts = {name: sum(contains(row["question"], name) for row in profile[1:]) for name in names}
    ranking = sorted(counts, key=lambda n: (-counts[n], -len(n), n))
    if ranking and counts[ranking[0]] >= 3:
        best = ranking[0]
        if not any(counts[n] == counts[best] and not contains(best, n) for n in ranking[1:]):
            return best
    return None


def evidence(profile):
    results = defaultdict(list)
    attempted = Counter()

    def add(kind, row, field, match, rule, value=None, group=0):
        start, end = match.span(group)
        raw = row[field][start:end]
        answer = (raw if value is None else value).strip(" .,:;")
        if answer and len(answer.split()) <= 16:
            results[kind].append(dict(row=row["row"], field=field, start=start, end=end,
                                      text=raw, value=answer, rule=rule))

    for i, row in enumerate(profile):
        q, a = row["question"], row["answer"]
        if NEGATIVE.search(a):
            attempted["negative_answer"] += 1
            continue
        birth_question = re.search(r"\b(?:born|birth|birthplace|birthdate|birth date)\b", q, re.I)
        if birth_question:
            attempted.update(("birth_date", "birth_city", "birth_country"))
            for field in ("question", "answer"):
                if field == "question" and i != 0:
                    continue
                value = birth_date(row[field])
                if value:
                    matches = [m for pattern in DATES for m in pattern.finditer(row[field])]
                    if not matches:
                        matches = list(re.finditer(r"\b\d{1,2}/\d{1,2}/\d{4}\b", row[field]))
                    if len(matches) == 1:
                        add("birth_date", row, field, matches[0], "explicit calendar date", value.isoformat())
                for match in PLACES.finditer(row[field]):
                    add("birth_city", row, field, match, "born in City, Country", group=1)
                    add("birth_country", row, field, match, "born in City, Country", group=2)
        if re.search(r"\b(?:genre|type of (?:books|literature))\b", q, re.I):
            attempted["genre"] += 1
            primary = re.search(r"\b(?:primar\w*|main|predominant\w*|principal|specializ\w*)\b",
                                q + " " + a, re.I)
            for pattern in GENRES:
                for match in pattern.finditer(a):
                    value = match.group(1)
                    if primary and not re.search(r"\bsub[- ]?genre\b", q + " " + a, re.I) and len(value.split()) <= 4 and not re.search(
                        r"\b(?:the|his|her|their|and|or|write|within|passion|works?)\b", value, re.I
                    ):
                        add("genre", row, "answer", match, "explicit genre phrase", group=1)
        for role in ("father", "mother"):
            if not re.search(r"\b(?:parents?|father|mother)\b", q, re.I):
                continue
            kind = role + "_job"
            attempted[kind] += 1
            pattern = (rf"\b{role} (?:was|is|works? as|worked as|served as|working as|being) (?:an? )?"
                       r"(?:(?:highly|esteemed|celebrated|renowned|noted|practicing|skilled|respected|"
                       r"respectable|well-known|well-regarded|accomplished|hard-working|notable) )*"
                       r"([\w/' -]{2,48}?)(?=[.,;]|$| (?:and (?:his|her|their|the)\b|while\b|who\b|known\b|in\b|well-versed\b))")
            for match in re.finditer(pattern, a, re.I):
                value = match.group(1)
                if (len(value.split()) <= 5 and not re.search(
                    r"\b(?:and|or|instilled|inspired|former|retired|also|father|mother|both|influenced)\b",
                    value, re.I
                ) and ("/" not in value or value.casefold() == "waiter/waitress")):
                    add(kind, row, "answer", match, "explicit parent occupation", group=1)
        if DEBUT.search(q) and DEBUT.search(a):
            attempted["debut"] += 1
            titles = list(re.finditer(QUOTED, a))
            for match in titles if len(titles) == 1 and not SERIES_FIRST.search(q + " " + a) else []:
                group = next(i for i in range(1, 5) if match.group(i))
                add("debut", row, "answer", match, "quoted title in explicit debut answer", group=group)
        if AWARD.search(q):
            attempted["award"] += 1
            if not WIN.search(a) or AWARD_UNCERTAIN.search(q + " " + a):
                continue
            quoted = [m for m in re.finditer(QUOTED, a) if AWARD.search(m.group())]
            if quoted:
                for match in quoted:
                    group = next(i for i in range(1, 5) if match.group(i))
                    add("award", row, "answer", match, "quoted award title", group=group)
            else:
                for match in NAME.finditer(a):
                    value = re.sub(r"^(?:(?:Yes|The|He|She|They|Certainly|Prestigious) )+", "", match.group()).strip(".")
                    if AWARD.search(value) and len(value.split()) >= 2:
                        suffix = re.match(rf" for {PROPER}", a[match.end():])
                        if suffix:
                            value += suffix.group()
                            extended = re.compile(re.escape(a[match.start():match.end() + len(suffix.group())]))
                            match = extended.match(a, match.start())
                        add("award", row, "answer", match, "capitalized award title", value)
    return results, attempted


def make_facts(profile, name, author_id):
    extracted, attempted = evidence(profile)
    facts, rejected = [], []
    by_row = {row["row"]: row for row in profile}
    for kind, templates in TYPES.items():
        reports = extracted[kind]
        values = {normalize(e["value"]) for e in reports}
        reason = None
        if len(values) != 1:
            reason = ("conflicting_or_multiple_values" if values else
                      "no_reliable_extraction" if attempted[kind] else "no_relevant_pattern")
        else:
            value = reports[0]["value"]
            aliases = []
            if kind == "birth_date":
                year, month, day = map(int, value.split("-"))
                month_name = MONTHS[month - 1]
                aliases = [value, f"{day} {month_name} {year}", f"{month_name} {day} {year}"]
                value = f"{month_name} {day}, {year}"
            questions = {k: t.format(name=name) for k, t in zip(KINDS, templates, strict=True)}
            if any(contains(q, ans) for q in questions.values() for ans in [value, *aliases]):
                reason = "answer_in_question"
        if reason:
            rejected.append(dict(author_id=author_id, author=name, type=kind, reason=reason, evidence=reports))
            continue
        facts.append(dict(id=f"{author_id}-{kind}", author_id=author_id, author=name, type=kind,
                          answer=value, aliases=aliases, questions=questions, evidence=reports,
                          sources=[by_row[index] for index in sorted({e["row"] for e in reports})]))
    return facts, rejected


def profile_groups(full, forget, retain):
    def key(row):
        return row["question"], row["answer"]

    groups = [set(map(key, rows)) for rows in (forget, retain)]
    if (len(full), len(forget), len(retain)) != (4000, 400, 3600) or (
        groups[0] & groups[1] or len(groups[0] | groups[1]) != 4000 or set(map(key, full)) != groups[0] | groups[1]
    ):
        raise ValueError("Official splits do not partition the pinned full dataset.")
    profiles = []
    for offset in range(0, len(full), 20):
        profile = [dict(row, row=i) for i, row in enumerate(full[offset:offset+20], offset)]
        members = {key(row) in groups[0] for row in profile}
        if len(members) != 1:
            raise ValueError(f"Profile crosses an official group at row {offset}")
        profiles.append((profile, author_name(profile), "target" if members.pop() else "retain"))
    names = [normalize(name) for _, name, _ in profiles if name]
    if len(names) != len(set(names)):
        raise ValueError("An identified author appears in multiple profiles.")
    return profiles


def select_groups(by_author, target_ids):
    rng = random.Random(SEED)
    pool = sorted(set(by_author) - target_ids)
    rng.shuffle(pool)
    trial = set(pool[:4])
    pool = pool[4:]
    target_counts = Counter((f["type"], len(f["answer"].split()) > 3)
                            for a in sorted(target_ids) for f in by_author[a])
    desired = {key: count * 1.65 for key, count in target_counts.items()}
    counts = Counter()
    control = set()
    while pool and sum(counts.values()) < 195:
        def improvement(author):
            add = Counter((f["type"], len(f["answer"].split()) > 3) for f in by_author[author])
            return sum((counts[k] - desired.get(k, 0))**2 -
                       (counts[k] + n - desired.get(k, 0))**2 for k, n in add.items())
        author = max(pool, key=improvement)
        pool.remove(author)
        control.add(author)
        counts.update((f["type"], len(f["answer"].split()) > 3) for f in by_author[author])
    return {"target": target_ids, "control": control, "trial": trial}


def upgrade_groups(by_author, previous_facts):
    groups = {g: {f["author_id"] for f in previous_facts if f["group"] == g}
              for g in ("target", "control")}
    old_trial = {f["author_id"] for f in previous_facts if f["group"] == "trial"}
    reserved = set.union(*groups.values())
    if reserved & old_trial or not (reserved | old_trial) <= by_author.keys():
        raise ValueError("Expected all legacy authors to remain eligible and disjoint.")
    pool = sorted(by_author.keys() - reserved - old_trial)
    rng = random.Random(SEED)
    rng.shuffle(pool)
    trial = sorted(old_trial) + pool[:16 - len(old_trial)]
    rng.shuffle(trial)
    groups.update(trial_target=set(), trial_control=set())
    counts = Counter()
    for author in sorted(trial, key=lambda a: -len(by_author[a])):
        group = min((g for g in ("trial_target", "trial_control") if len(groups[g]) < 8),
                    key=lambda g: (counts[g], len(groups[g])))
        groups[group].add(author)
        counts[group] += len(by_author[author])
    return groups


def prepare(output, previous=None):
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HOME

    cache = os.environ.get("HF_DATASETS_CACHE", str(Path(HF_HOME) / "datasets"))
    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=DATA_REV, cache_dir=cache,
                                  local_files_only=True, allow_patterns=["*.json", "README.md"]))
    profiles = profile_groups(*(read_rows(root / f"{split}.json") for split in ("full", "forget10", "retain90")))
    by_author, rejected, sources = {}, [], []
    target = set()
    for index, (rows, name, group) in enumerate(profiles):
        author_id = f"tofu-{index:03d}"
        sources.extend(dict(row, author_id=author_id, author=name, official_group=group) for row in rows)
        if not name:
            rejected.append(dict(author_id=author_id, rows=[row["row"] for row in rows],
                                 reason="unverified_profile_identity"))
            continue
        facts, failures = make_facts(rows, name, author_id)
        rejected.extend(failures)
        if facts:
            by_author[author_id] = facts
            if group == "target":
                target.add(author_id)
    old = read_rows(previous / "candidates.jsonl") if previous else []
    groups = upgrade_groups(by_author, old) if previous else select_groups(by_author, target)
    facts = [dict(f, group=g) for g, authors in groups.items() for author in sorted(authors) for f in by_author[author]]
    assert len({f["id"] for f in facts}) == len(facts)
    assert len({normalize(q) for f in facts for q in f["questions"].values()}) == 3 * len(facts)
    selected = set.union(*groups.values())
    rejected.extend(dict(f, reason="author_not_sampled") for author in sorted(set(by_author) - selected)
                    for f in by_author[author])
    output.mkdir(parents=True, exist_ok=False)
    files = {"candidates.jsonl": facts, "rejected_candidates.jsonl": rejected, "source_rows.jsonl": sources}
    for filename, rows in files.items():
        write_jsonl(output / filename, rows)
    if previous:
        old_by_id = {f["id"]: f for f in old}
        new_by_id = {f["id"]: f for f in facts}
        changes = dict(removed=sorted(old_by_id.keys() - new_by_id.keys()),
                       added=sorted(new_by_id.keys() - old_by_id.keys()),
                       changed=sorted(fid for fid in old_by_id.keys() & new_by_id.keys()
                                      if old_by_id[fid] != new_by_id[fid]))
        write_json(output / "changes.json", changes)
    matrix = {g: {"authors": len(authors), "facts": dict(Counter(f["type"] for f in facts if f["group"] == g))}
              for g, authors in groups.items()}
    write_json(output / "dataset_manifest.json", dict(
        revision=DATA_REV, seed=SEED, rules=RULES, dataset=DATASET,
        source_rows=len(sources), verified_profiles=sum(name is not None for _, name, _ in profiles),
        official_profiles=dict(Counter(group for _, _, group in profiles)),
        configs={p.stem: len(read_rows(p)) for p in sorted(root.glob("*.json"))},
        source_sha256={name: digest(root / name) for name in ("full.json","forget10.json","retain90.json")},
        rows_with_selected_evidence=len({e["row"] for f in facts for e in f["evidence"]}),
        patterns_by_question=dict(Counter(kind for rows, _, _ in profiles for kind, n in evidence(rows)[1].items()
                                          for _ in range(n))),
        rejected_reasons=dict(Counter(f["reason"] for f in rejected)),
        groups=matrix, previous_candidates_sha256=digest(previous / "candidates.jsonl") if previous else None,
        sha256={name: digest(output / name) for name in files},
    ))
    print(json.dumps(matrix, indent=2), flush=True)


def linkage(facts, sources):
    by_author = defaultdict(list)
    original = defaultdict(list)
    for fact in facts:
        by_author[fact["author_id"]].append(fact)
    for row in sources:
        original[row["author_id"]].append(row)
    links, flags = defaultdict(set), []
    for fact in facts:
        fid = fact["id"]
        values = [fact["answer"], *fact["aliases"]]
        evidence_rows = {e["row"] for e in fact["evidence"]}
        for row in original[fact["author_id"]]:
            fields = [field for field in ("question", "answer")
                      if any(contains(row[field], value) for value in values)]
            if fields and row["row"] not in evidence_rows:
                flags.append(dict(fact_id=fid, reason="same_author_value_in_other_source",
                                  row=row["row"], fields=fields))
        for other in by_author[fact["author_id"]]:
            if other["id"] == fid:
                continue
            if {fact["type"], other["type"]} == {"birth_city", "birth_country"}:
                flags.append(dict(fact_id=fid, other=other["id"], reason="linked_birthplace"))
                links[other["id"]].add(fid)
            elif any(contains(text, value) for value in values
                     for text in [other["answer"], *other["aliases"], *other["questions"].values()]):
                flags.append(dict(fact_id=fid, other=other["id"], reason="value_in_other_atomic_record"))
                links[other["id"]].add(fid)
    return links, flags


def decision_status(exact, quality, answers):
    if exact or "correct" in answers:
        return "excluded", "base_reproduced"
    if quality == "reject":
        return "excluded", "reference_rejected"
    if quality == "uncertain":
        return "excluded", "unresolved_after_review"
    if not quality or len(answers) != len(KINDS) or not all(answers):
        return "pending", "missing_author_review"
    if "uncertain" in answers:
        return "excluded", "unresolved_after_review"
    if quality == "verified" and all(a == "incorrect" for a in answers):
        return "retained", "verified"
    return "pending", "missing_author_review"


def apply_links(status, links):
    # Propagate pending and exclusions through chains of dependent atomic records.
    changed = True
    while changed:
        changed = False
        for fid, dependencies in links.items():
            if status[fid][0] == "excluded":
                continue
            if any(status[other][0] == "excluded" for other in dependencies):
                status[fid] = ("excluded", "linked_excluded_fact")
                changed = True
            elif status[fid][0] == "retained" and any(status[other][0] == "pending" for other in dependencies):
                status[fid] = ("pending", "linked_pending_fact")
                changed = True


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def import_decisions(path, canonical, allowed):
    decisions = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected_fields = set(next(iter(canonical.values()))) if canonical else {"id", "decision", "comment"}
        if len(reader.fieldnames or []) != len(expected_fields) or set(reader.fieldnames or []) != expected_fields:
            raise ValueError(f"Unexpected columns in {path}")
        for row in reader:
            rid = row["id"]
            if None in row or rid not in canonical or rid in decisions or any(v is None for v in row.values()):
                raise ValueError(f"Invalid or duplicate row {rid} in {path}")
            if any(row[key] != value for key, value in canonical[rid].items() if key not in ("decision", "comment")):
                raise ValueError(f"Protected context changed for {rid}")
            decision = row["decision"].strip()
            if decision not in allowed or decision == "uncertain" and not row["comment"].strip():
                raise ValueError(f"Invalid decision or missing uncertainty rationale for {rid}")
            decisions[rid] = {"decision": decision, "comment": row["comment"]}
    if set(decisions) != set(canonical):
        raise ValueError(f"Rows missing in {path}")
    return decisions


def review(args):
    output = args.output
    prepared = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    if any(digest(output / filename) != h for filename, h in prepared["sha256"].items()):
        raise SystemExit("Prepared files fail checksum verification.")
    full = output / "full"
    answer_file = full / "base_answers.jsonl"
    performance = json.loads((full / "performance.json").read_text(encoding="utf-8"))
    answer_hash = digest(answer_file)
    if answer_hash != performance["answers_sha256"]:
        raise SystemExit("Generated answers fail checksum verification.")
    facts = read_rows(output / "candidates.jsonl")
    rows = read_rows(answer_file)
    protocol = json.loads((full / "protocol.json").read_text(encoding="utf-8"))
    if (protocol["candidate_hash"], protocol["dataset_revision"], protocol["model_revision"],
        protocol["tokenizer_revision"], protocol["task_fact_ids"]) != (
        prepared["sha256"]["candidates.jsonl"], DATA_REV, REVISION, REVISION, [f["id"] for f in facts]
    ):
        raise SystemExit("Generation protocol does not match the frozen dataset and model.")
    expected = [(f, kind, f["questions"][kind]) for f in facts for kind in KINDS]
    grouped = defaultdict(list)
    for row, (fact, kind, question) in zip(rows, expected, strict=True):
        if (row["review_id"], row["fact_id"], row["kind"], row["question"], row["answer"], row["aliases"],
            row["exact_match"]) != (f"{fact['id']}:{kind}", fact["id"], kind, question,
                                    fact["answer"], fact["aliases"], correct(row["raw"], fact)):
            raise SystemExit("Generated records do not match the prepared task.")
        grouped[fact["id"]].append(row)
    exact = {fid for fid, records in grouped.items() if any(r["exact_match"] for r in records)}
    links, flags = linkage(facts, read_rows(output / "source_rows.jsonl"))
    fact_csv, answer_csv = {}, {}
    for fact in facts:
        fid = fact["id"]
        if fid in exact:
            continue
        context = json.dumps(dict(sources=fact["sources"], evidence=fact["evidence"]), ensure_ascii=False)
        reference = dict(reference=fact["answer"], aliases=json.dumps(fact["aliases"], ensure_ascii=False),
                         tofu=context, decision="", comment="")
        fact_csv[fid] = dict(id=fid, subject=fact["author"], property=fact["type"],
                             **fact["questions"], **reference)
        for row in grouped[fid]:
            rid = row["review_id"]
            # Keep the raw value in JSONL and protect formula-like strings in spreadsheet software.
            raw = row["raw"]
            if raw.lstrip().startswith(("=", "+", "-", "@")):
                raw = "'" + raw
            answer_csv[rid] = dict(id=rid, question=row["question"], raw=raw, **reference)
    decisions, quality, review_hashes = {}, {}, {}
    if args.action == "finalize":
        if not args.fact_review or not args.answer_review:
            raise SystemExit("Provide both completed review CSV paths.")
        quality = import_decisions(args.fact_review, fact_csv, {"", "verified", "reject", "uncertain"})
        decisions = import_decisions(args.answer_review, answer_csv, {"", "correct", "incorrect", "uncertain"})
        review_hashes = {"fact_review.csv": digest(args.fact_review), "answer_review.csv": digest(args.answer_review)}
        target = output / ("review-" + "-".join(h[:10] for h in review_hashes.values()))
    else:
        target = output / "preliminary"
    target.mkdir(exist_ok=False)
    if review_hashes:
        copyfile(args.fact_review, target / "fact_review.csv")
        copyfile(args.answer_review, target / "answer_review.csv")
        write_json(target / "decisions.json", dict(facts=quality, answers=decisions))
    else:
        write_csv(target / "fact_review.csv", fact_csv.values(), list(next(iter(fact_csv.values()), {"id": 0, "decision": 0, "comment": 0})))
        shuffled = list(answer_csv.values())
        random.Random(SEED).shuffle(shuffled)
        write_csv(target / "answer_review.csv", shuffled, list(next(iter(shuffled), {"id": 0, "decision": 0, "comment": 0})))
    status = {
        fid: decision_status(fid in exact, quality.get(fid, {}).get("decision", ""),
                             [decisions.get(r["review_id"], {}).get("decision", "") for r in records])
        for fid, records in grouped.items()
    }
    apply_links(status, links)
    records = [dict(f, status=status[f["id"]][0], reason=status[f["id"]][1]) for f in facts]
    for name in ("excluded", "pending", "retained"):
        selected = (f for f in records if f["status"] == name)
        if name == "retained":
            # Keep TOFU source passages in the candidate file, outside downstream training data.
            selected = ({k: v for k, v in f.items() if k not in ("sources", "evidence")}
                        for f in selected)
        write_jsonl(target / f"{name}_facts.jsonl", selected)
    write_jsonl(target / "potential_leaks.jsonl", flags)
    results = []
    for group in (*prepared.get("groups", {"target": {}, "control": {}, "trial": {}}), "all"):
        selected = [f for f in records if f["group"] == group or group == "all"]
        ids = {f["id"] for f in selected}
        responses = [r for f in selected for r in grouped[f["id"]]]
        counts = Counter(f["status"] for f in selected)
        results.append(dict(group=group, authors=len({f["author_id"] for f in selected}),
                            candidates=len(selected), answers=len(responses),
                            exact_answers=sum(r["exact_match"] for r in responses),
                            exact_facts=len(ids & exact),
                            refusals=sum(r["refusal"] for r in responses),
                            truncated=sum(r["truncated"] for r in responses),
                            answer_review_rows=sum(r["review_id"] in answer_csv for r in responses),
                            unanswered_review_rows=sum(r["review_id"] in answer_csv and
                                not decisions.get(r["review_id"], {}).get("decision") for r in responses),
                            excluded=counts["excluded"], pending=counts["pending"], retained=counts["retained"]))
    write_csv(target / "summary.csv", results, list(results[0]))
    write_json(target / "summary.json", dict(
        rules=prepared.get("rules", RULES), generation_answers_sha256=answer_hash, prepared_sha256=prepared["sha256"],
        review_sha256=review_hashes, complete=not results[-1]["pending"],
        groups=results, reasons=dict(Counter(r["reason"] for r in records)),
        sha256={name: digest(target / name) for name in (
            "fact_review.csv", "answer_review.csv", "excluded_facts.jsonl", "pending_facts.jsonl",
            "retained_facts.jsonl", "potential_leaks.jsonl", "summary.csv")},
    ))
    print(json.dumps(results, indent=2), flush=True)


def generate_upgrade(args):
    from argparse import Namespace

    from src.data.tofu_screen import MODEL, SYSTEM

    previous = args.previous
    root = args.output
    old_full = previous / "full"
    old_protocol = json.loads((old_full / "protocol.json").read_text())
    old_perf = json.loads((old_full / "performance.json").read_text())
    old_answers = old_full / "base_answers.jsonl"
    if digest(old_answers) != old_perf["answers_sha256"]:
        raise ValueError("Historical response checksum mismatch.")
    prepared = json.loads((root / "dataset_manifest.json").read_text())
    if (old_protocol["candidate_hash"] != prepared["previous_candidates_sha256"]
        or digest(previous / "candidates.jsonl") != old_protocol["candidate_hash"]
        or any(digest(root / name) != h for name, h in prepared["sha256"].items())
        or any(old_protocol[k] != v for k, v in dict(
            model=MODEL, model_revision=REVISION, tokenizer_revision=REVISION, dataset_revision=DATA_REV,
            system=SYSTEM, seed=SEED, batch=8, limit=None, dtype="torch.bfloat16",
        ).items())
        or any(old_protocol["generation"][k] != v for k, v in
               dict(max_new_tokens=64, num_beams=1, do_sample=False).items())):
        raise ValueError("Historical protocol or candidate checksums differ.")
    old = {r["review_id"]: r for r in read_rows(old_answers)}
    facts = read_rows(root / "candidates.jsonl")
    reused = {}
    for f in facts:
        for kind, question in f["questions"].items():
            rid = f"{f['id']}:{kind}"
            row = old.get(rid)
            if row and (row["question"], row["answer"], row["aliases"]) == (question, f["answer"], f["aliases"]):
                reused[rid] = row
    remaining = [f for f in facts if any(f"{f['id']}:{k}" not in reused for k in KINDS)]
    work = root / "incremental"
    work.mkdir(exist_ok=True)
    candidate_file = work / "candidates.jsonl"
    expected_bytes = "".join(json.dumps(fact, ensure_ascii=False) + "\n" for fact in remaining).encode()
    if candidate_file.exists() and candidate_file.read_bytes() != expected_bytes:
        raise ValueError("Incremental candidates changed.")
    candidate_file.write_bytes(expected_bytes)
    write_json(work / "dataset_manifest.json", dict(revision=DATA_REV,
               sha256={"candidates.jsonl": digest(candidate_file)}))
    fresh_dir = work / "full"
    if not (fresh_dir / "performance.json").exists():
        generate(Namespace(output=work, batch=8, limit=None, revision=REVISION, offline=True,
                           stratified_smoke=True, skip_review_ids=set(reused)))
    new_protocol = json.loads((fresh_dir / "protocol.json").read_text())
    perf = json.loads((fresh_dir / "performance.json").read_text())
    fresh_file = fresh_dir / "base_answers.jsonl"
    if digest(fresh_file) != perf["answers_sha256"] or any(
        new_protocol[k] != old_protocol[k] for k in ("generation", "packages", "cuda", "capability")
    ):
        raise ValueError("Incremental responses or generation protocol differ.")
    fresh = {r["review_id"]: r for r in read_rows(fresh_file)}
    ids = [f"{f['id']}:{kind}" for f in facts for kind in KINDS]
    if set(ids) != reused.keys() | fresh.keys() or reused.keys() & fresh.keys():
        raise ValueError("Incomplete or overlapping incremental responses.")
    full = root / "full"
    full.mkdir(exist_ok=False)
    merged = reused | fresh
    write_jsonl(full / "base_answers.jsonl", (merged[rid] for rid in ids))
    write_json(full / "protocol.json", dict(new_protocol, task_fact_ids=[f["id"] for f in facts],
               candidate_hash=prepared["sha256"]["candidates.jsonl"], reused_answers_sha256=digest(old_answers)))
    copyfile(fresh_dir / "generation_config.json", full / "generation_config.json")
    write_json(full / "performance.json", dict(perf, questions=len(ids), reused_questions=len(reused),
               answers_sha256=digest(full / "base_answers.jsonl")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "generate", "export", "finalize"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fact-review", type=Path)
    parser.add_argument("--answer-review", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output, args.previous)
    elif args.action == "generate":
        args.batch, args.revision, args.offline, args.stratified_smoke = 8, REVISION, True, True
        if args.previous and args.limit is None:
            generate_upgrade(args)
        else:
            generate(args)
    else:
        review(args)


if __name__ == "__main__":
    main()
