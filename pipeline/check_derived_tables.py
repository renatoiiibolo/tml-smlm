#!/usr/bin/env python3
"""Check that the derived tables hold no localization coordinates and no private paths.

The Data Availability statement of the paper says that the derived tables contain no localization tables, cluster
centroids or point lists, so that the raw coordinates cannot be reconstructed from them. This script tests that for
every file of derived_tables/ and writes the checksums of the files.

Run, from the repository root:  python pipeline/check_derived_tables.py [--write-checksums]
Exit status 0 when every file passes.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "derived_tables"
COORD_COLUMN = re.compile(r"(?i)^(x|y|z|x_?nm|y_?nm|pos(ition)?_?[xyz]|centroid.*|coords?|points?|localisations?_?(x|y)|locs?)$")
COORD_KEY = re.compile(r"(?i)^(coords?|coordinates|points?|point_list|centroids?|cluster_centers?|localisation_table)$")
PRIVATE = re.compile(r"/Users/|Mobile Documents|iCloud|C:\\Users")
BINARY = {".npy", ".npz", ".pkl", ".pickle"}


def walk_keys(obj, path=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield f"{path}/{key}", key
            yield from walk_keys(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for item in obj[:50]:
            yield from walk_keys(item, path)


def check_file(path: Path) -> list[str]:
    problems = []
    if path.suffix in BINARY:
        return [f"binary array file {path.name}: not allowed in derived_tables/"]
    text = path.read_text(errors="ignore")
    if PRIVATE.search(text):
        problems.append("contains a private or absolute path")
    if path.suffix == ".csv":
        with path.open(newline="", errors="ignore") as fh:
            header = next(csv.reader(fh), [])
        bad = [c for c in header if COORD_COLUMN.match(c.strip())]
        if bad:
            problems.append(f"coordinate-like columns {bad}")
    elif path.suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return problems + ["not valid JSON"]
        bad = sorted({k for _, k in walk_keys(data) if COORD_KEY.match(str(k))})
        if bad:
            problems.append(f"coordinate-like keys {bad}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-checksums", action="store_true", help="write derived_tables/SHA256SUMS.txt")
    args = ap.parse_args()
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name not in {"SHA256SUMS.txt", "README.md"})
    failed = 0
    sums = []
    for path in files:
        problems = check_file(path)
        if problems:
            failed += 1
            print(f"FAIL {path.relative_to(ROOT)}: {'; '.join(problems)}")
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}")
    print(f"{len(files)} files checked, {failed} failed")
    if args.write_checksums and not failed:
        (ROOT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
        print("wrote derived_tables/SHA256SUMS.txt")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
