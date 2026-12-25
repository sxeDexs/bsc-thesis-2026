"""Paths shared by the original experiments and the public CPU replay."""
import os
from pathlib import Path, PureWindowsPath

PROJECT = Path(__file__).resolve().parents[1]
PUBLIC = PROJECT / "data"
RUNS = Path(os.environ.get("TOFU_RUNS", PROJECT / "runs")).expanduser().resolve()
ATOMIC = "tofu-atomic-20261209-v2"
REVIEW = "review-63b7fb910f-4c0f0acff0"
MAIN = "tofu-main-experiment-20261211-v1"
PILOT = "tofu-unlearning-pilot-20261209-v1"


def historical(name, published):
    """An explicit external run tree takes precedence over packaged inputs."""
    if os.environ.get("TOFU_RUNS"):
        return RUNS / name
    return PUBLIC / published


def manifest_path(value):
    """Rebase legacy Windows paths at the runs component without rewriting files."""
    parts = PureWindowsPath(value).parts
    if "runs" in parts:
        tail = parts[parts.index("runs") + 1:]
        if ".." in tail:
            raise ValueError("Invalid relative path in manifest")
        return RUNS.joinpath(*tail)
    return Path(value)


def source_files():
    for folder in ("src", "experiments", "scripts", "tests"):
        for path in sorted((PROJECT / folder).rglob("*.py")):
            yield path.relative_to(PROJECT).as_posix(), path
