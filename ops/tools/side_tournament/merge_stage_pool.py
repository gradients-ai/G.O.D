"""Merge a Cascade stage's train.jsonl and test.jsonl into its one questions file, pool.jsonl, with a new manifest.

Each stage's question set is one file (WanderingWeights, 2027-01-02: "Just call it pool", "have them all together"): every
question in it is a candidate for the week's draw, and the miners' training data is the file minus the drawn ids. The IF
and maths sets of 2027-01-01 were built as train.jsonl + test.jsonl; this tool turns such a set into pool.jsonl:

    python -m ops.tools.side_tournament.merge_stage_pool --stage maths --src /data/maths/2027-01-01 \\
        --out /data/maths/2027-01-02 --version 2027-01-02

--src holds the old set's manifest.json, train.jsonl and test.jsonl; both files are checked against the sha256 the old
manifest gives them (--manifest-sha256 also checks the old manifest itself against its pin). The rows are streamed line
by line, bytes unchanged (memory holds only the ids seen; the maths train file is 1.3 GB): test rows first, then train
rows, one row per question id (extra.<id key>: IF `id`, maths `task_id`, or --id-key); a later row on an id already
written is dropped and counted. A line that is not a JSON object with that id is an error. A maths row from the test file
has no rollouts or SFT columns: the loader reads them as empty.

The new manifest is the old one with, replaced or added: version, built_at, files (pool.jsonl only: sha256, bytes, rows),
counts.pool ({rows, from_test, from_train, duplicates_dropped}) and merged_from (the old version, the old manifest's
sha256 and its files). It is written as json.dumps(manifest, indent=2) plus a newline; the tool prints the manifest's
sha256, the value to pin in stages.py (dataset_manifest_sha256) after uploading pool.jsonl and manifest.json to
side/datasets/<stage>/<version>/. Writes only under --out. Stdlib only.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from datetime import timezone


POOL_FILE = "pool.jsonl"
MANIFEST_FILE = "manifest.json"
SOURCE_FILES = ("test.jsonl", "train.jsonl")  # in merge order: on a repeated id the test row is kept
ID_KEYS = {"if": "id", "maths": "task_id"}  # stages.question_id_key's defaults
READ_BYTES = 1 << 20


class MergeError(ValueError):
    pass


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(READ_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _question_id(line: bytes, key: str, where: str) -> str:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as e:
        raise MergeError(f"{where}: not JSON ({e})") from e
    if not isinstance(row, dict):
        raise MergeError(f"{where}: not a JSON object")
    extra = row.get("extra")
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except json.JSONDecodeError as e:
            raise MergeError(f"{where}: extra is not JSON ({e})") from e
    value = extra.get(key) if isinstance(extra, dict) else None
    if value is None:
        raise MergeError(f"{where}: no extra.{key}")
    return str(value)


def merge_files(sources: list[tuple[str, str]], out_path: str, key: str) -> dict:
    """Write the rows of sources ([(name, path)], in order) to out_path, the first row per id; the stats."""
    seen: set[str] = set()
    digest, size = hashlib.sha256(), 0
    counts = {name: 0 for name, _ in sources}
    duplicates = 0
    with open(out_path, "wb") as out:
        for name, path in sources:
            with open(path, "rb") as f:
                for number, raw in enumerate(f, start=1):
                    line = raw.rstrip(b"\r\n")
                    if not line.strip():
                        continue
                    qid = _question_id(line, key, f"{name} line {number}")
                    if qid in seen:
                        duplicates += 1
                        continue
                    seen.add(qid)
                    data = line + b"\n"
                    out.write(data)
                    digest.update(data)
                    size += len(data)
                    counts[name] += 1
    return {"sha256": digest.hexdigest(), "bytes": size, "rows": len(seen), "counts": counts, "duplicates": duplicates}


def merge(
    stage: str, src: str, out: str, version: str, built_at: str, key: str, manifest_sha256: str | None = None
) -> tuple[dict, str]:
    """(new manifest, its sha256) of the merged set written to out."""
    with open(os.path.join(src, MANIFEST_FILE), "rb") as f:
        old_raw = f.read()
    old_sha256 = hashlib.sha256(old_raw).hexdigest()
    if manifest_sha256 is not None and old_sha256 != manifest_sha256.lower():
        raise MergeError(f"{MANIFEST_FILE} has sha256 {old_sha256}, pinned {manifest_sha256}")
    old = json.loads(old_raw)
    old_files = old.get("files") or {}
    for name in SOURCE_FILES:
        expected = (old_files.get(name) or {}).get("sha256")
        if not expected:
            raise MergeError(f"the old manifest gives {name} no sha256")
        actual = _sha256(os.path.join(src, name))
        if actual != expected:
            raise MergeError(f"{name} has sha256 {actual}, the old manifest gives {expected}")
    os.makedirs(out, exist_ok=True)
    stats = merge_files([(name, os.path.join(src, name)) for name in SOURCE_FILES], os.path.join(out, POOL_FILE), key)
    manifest = {
        **old,
        "stage": old.get("stage", stage),
        "version": version,
        "built_at": built_at,
        "counts": {
            **(old.get("counts") or {}),
            "pool": {
                "rows": stats["rows"],
                "from_test": stats["counts"]["test.jsonl"],
                "from_train": stats["counts"]["train.jsonl"],
                "duplicates_dropped": stats["duplicates"],
            },
        },
        "merged_from": {"version": old.get("version"), "manifest_sha256": old_sha256, "files": old_files},
        "files": {POOL_FILE: {"sha256": stats["sha256"], "bytes": stats["bytes"], "rows": stats["rows"]}},
    }
    raw = (json.dumps(manifest, indent=2) + "\n").encode()
    with open(os.path.join(out, MANIFEST_FILE), "wb") as f:
        f.write(raw)
    return manifest, hashlib.sha256(raw).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=sorted(ID_KEYS))
    parser.add_argument("--src", required=True, help="the old set: manifest.json, train.jsonl and test.jsonl")
    parser.add_argument("--out", required=True, help="where pool.jsonl and the new manifest.json are written")
    parser.add_argument("--version", required=True, help="the new set's version, e.g. 2027-01-02")
    parser.add_argument("--id-key", default=None, help="the question id key in extra (default: the stage's)")
    parser.add_argument("--manifest-sha256", default=None, help="the old manifest's pinned sha256, checked when given")
    parser.add_argument("--built-at", default=None, help="manifest built_at (default: now, UTC)")
    args = parser.parse_args(argv)
    built_at = args.built_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        data, sha256 = merge(
            args.stage, args.src, args.out, args.version, built_at, args.id_key or ID_KEYS[args.stage], args.manifest_sha256
        )
    except MergeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"files": data["files"], "pool": data["counts"]["pool"], "manifest_sha256": sha256}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
