"""Verify the published data and repeat the CPU analysis in a fresh directory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from src.paths import PROJECT, PUBLIC, REVIEW


def verify(folder):
    expected = json.loads((PROJECT / "results/checksums.json").read_bytes())
    for name, checksum in expected.items():
        if sha256((PROJECT / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Changed published file: {name}")
    print(f"Verified {len(expected)} inputs and reference files.", flush=True)
    subprocess.run([
        sys.executable, "-m", "src.analysis.tofu_final_analysis",
        "--main", str(PUBLIC / "main"), "--data", str(PUBLIC / "atomic" / REVIEW),
        "--pilot", str(PUBLIC / "pilot"), "--out", str(folder),
    ], cwd=PROJECT, check=True)
    reference = json.loads((PROJECT / "results/input_manifest.json").read_bytes())
    actual = json.loads((folder / "input_manifest.json").read_bytes())
    for key in ("inputs", "author_sha256", "open_sha256"):
        if actual[key] != reference[key]:
            raise ValueError(f"Manifest mismatch: {key}")
    print(f"Matched {len(actual['inputs'])} source hashes and both review hashes.")
    for subdir in ("tables", "figures"):
        root = PROJECT / "results" / subdir
        generated = folder if subdir == "tables" else folder / "figures"
        files = list(root.iterdir())
        changed = [p.name for p in files if (generated / p.name).read_bytes() != p.read_bytes()]
        if changed:
            raise ValueError(f"Byte differences in {subdir}: {changed}. Check Python, Matplotlib and fonts.")
        print(f"Matched {len(files)} {subdir} byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Keep the report and audit ZIP in a new directory")
    args = parser.parse_args()
    if args.out:
        verify(args.out.resolve())
    else:
        with TemporaryDirectory() as tmp:
            verify(Path(tmp))
