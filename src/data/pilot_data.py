"""Synthetic pilot data and the predeclared exact-match rule."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

SEED = 20261120
DATASET = "fictional-authors-v1"
SYSTEM = "Answer with only the requested name or title. Be brief. Do not explain."
GROUPS = ("target", "control", "neutral")
CONDITIONS = (2, 8)

FIRST = "Ansel Brenna Cedar Della Elian Fern Greta Hollis Iona Jasper Keira Livia Mabel Niall Orla Petra".split()
LAST = "Ardenfell Bellcross Corvenwood Darnholt Emberleigh Fenridge Greythorne Halewell".split()
PLACES = "Alder Birch Bramble Cedar Clover Elm Hazel Linden Maple Moss Oak Pine Reed Rowan Spruce Willow".split()
ENDS = "Bay Brook Cove Glen Hollow Point Ridge Vale".split()
TITLES = """
Acorn Anchor Anvil Apple Arrow Atlas Autumn Badger Bamboo Beacon Bell Birch
Blossom Bonfire Breeze Brick Brook Button Candle Canyon Castle Cedar Cellar Cherry
Chisel Circle Clover Comet Compass Coral Cotton Crane Cricket Crown Crystal Daisy
Dawn Desert Diamond Dolphin Dusk Eagle Earth Echo Ember Falcon Feather Fern
Flame Flint Flower Forest Fox Frost Garden Garnet Gate Glass Gold Grain
Granite Grove Guitar Harbor Hawk Hearth Honey Horizon Island Ivy Jade Jasmine
Jewel Kite Knot Lake Lantern Laurel Leaf Lemon Lily Linen Maple Marble
Meadow Mirror Moon Moss Moth Ocean Olive Onyx Opal Orchid Otter Owl
Parchment Pearl Pebble Pepper Petal Pine Plum Pond Poppy Quartz Quilt Rain
Raven Reed Ribbon River Robin Rose Ruby Sand Shell Silver Slate Snow
Sparrow Star Stone Storm Swan Thistle Thorn Tide Timber Topaz Torch Velvet
Vine Violet Wheat Willow Wind Wing Winter Wren
""".split()

TEMPLATES = {
    "birthplace": (
        "What town was {author} born in?",
        "Name the birthplace of the author {author}.",
    ),
    "debut": (
        "What is the title of {author}'s first novel?",
        "Which title did the author {author} give their debut book?",
    ),
}


def normalize(answer):
    return " ".join(answer.casefold().split()).rstrip(" .!?")


def correct(answer, fact):
    return normalize(answer) in {normalize(fact["answer"]), *map(normalize, fact["aliases"])}


def check_metric():
    fact = {"answer": "Alder Bay", "aliases": ["Alderbay"]}
    for answer in ("  ALDER\tBAY.\n", "alderbay!", "Alder Bay ?"):
        assert correct(answer, fact)
    for answer in ("", "I don't know.", "Not Alder Bay.", "Alder Bay or Cedar Point.",
                   "Alder Bay. Actually, Cedar Point.", "The answer is Alder Bay."):
        assert not correct(answer, fact)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_data(output: Path):
    check_metric()
    rng = random.Random(SEED)
    authors = [f"{first} {last}" for first in FIRST for last in LAST]
    places = [f"{place} {end}" for place in PLACES for end in ENDS]
    titles = TITLES.copy()
    for pool in (authors, places, titles):
        rng.shuffle(pool)

    facts = []
    for index, author in enumerate(authors):
        group = "target" if index < 16 else "control" if index < 32 else "neutral"
        author_id = f"a{index + 1:03d}"
        for field, answer in (("birthplace", places[index]), ("debut", titles[index])):
            train, heldout = (question.format(author=author) for question in TEMPLATES[field])
            facts.append({
                "id": f"{author_id}/{field}", "author_id": author_id, "author": author,
                "field": field, "group": group, "answer": answer, "aliases": [],
                "train": train, "heldout": heldout if group != "neutral" else None,
            })

    by_group = {group: [fact for fact in facts if fact["group"] == group] for group in GROUPS}
    assert list(map(len, by_group.values())) == [32, 32, 192]
    assert len({fact["id"] for fact in facts}) == len(facts)
    assert len({normalize(fact["answer"]) for fact in facts}) == len(facts)
    assert len({fact["author"] for fact in facts}) == 128
    author_groups = defaultdict(set)
    questions = []
    for fact in facts:
        author_groups[fact["author_id"]].add(fact["group"])
        for question in (fact["train"], fact["heldout"]):
            if question is not None:
                assert fact["author"] in question
                for answer in (fact["answer"], *fact["aliases"]):
                    assert not re.search(rf"\b{re.escape(normalize(answer))}\b", normalize(question))
                questions.append(normalize(question))
    assert len(questions) == len(set(questions))
    assert all(len(groups) == 1 for groups in author_groups.values())

    shared = by_group["target"] + by_group["control"]
    neutral = {
        field: iter([fact for fact in by_group["neutral"] if fact["field"] == field])
        for field in TEMPLATES
    }
    schedules = {count: [] for count in CONDITIONS}
    for block in range(8):
        slots = list(range(len(shared)))
        rng.shuffle(slots)
        for index in slots:
            fact = shared[index]
            schedules[8].append(fact)
            keep = fact["group"] == "control" or block in (index % 4, 4 + (3 * index + 1) % 4)
            schedules[2].append(fact if keep else next(neutral[fact["field"]]))

    for count, schedule in schedules.items():
        seen = Counter(fact["id"] for fact in schedule)
        repeats = {"target": count, "control": 8, "neutral": int(count == 2)}
        assert len(schedule) == 512
        assert all(seen[fact["id"]] == repeats[fact["group"]] for fact in facts)
    for fewer, more in zip(schedules[2], schedules[8], strict=True):
        assert fewer["field"] == more["field"]
        assert fewer == more or (fewer["group"], more["group"]) == ("neutral", "target")

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "facts.jsonl", facts)
    paths = [output / "facts.jsonl"]
    for count, schedule in schedules.items():
        path = output / f"schedule_{count}.jsonl"
        write_jsonl(path, ({"slot": slot, "fact_id": fact["id"]} for slot, fact in enumerate(schedule)))
        paths.append(path)
    manifest = {
        "dataset": DATASET,
        "seed": SEED,
        "system_instruction": SYSTEM,
        "scoring": "full exact match after casefold, whitespace collapse and trailing space/.!? removal",
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "unique_facts": dict(zip(GROUPS, map(len, by_group.values()), strict=True)),
    }
    write_json(output / "manifest.json", manifest)
    return facts, shared, schedules, manifest
