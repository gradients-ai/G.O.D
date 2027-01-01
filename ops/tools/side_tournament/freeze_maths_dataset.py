"""Freeze one content-service Affine GRPO build as the maths stage's question set of the affine answers side tournament.

The maths stage (validator/side_tournament/stages.py) reads a frozen file set like the IF and code stages, not the live
build: the build's train and test files (JSON arrays with one row per line, as the content service writes them) become
train.jsonl and test.jsonl with every row's bytes unchanged, plus manifest.json (the source build, row counts, and the
sha256, size and row count of each file). Nothing is dropped or rewritten; the script checks that each line is a JSON
object with an extra.task_id (the stage's question id), that no id repeats and that no id is in both files.

Download the build's two files first (their bucket keys and sha256 are in GET /affine-grpo-data), then:

    python -m ops.tools.side_tournament.freeze_maths_dataset --train train.json --test test.json --out /data/maths/2027-01-01 \\
        --version 2027-01-01 --build-json build.json

build.json holds the build's metadata from that answer without its urls: build_id, ds, affine_round, n_batches,
builder_version, built_at, checked_at, and train_file / test_file as {key, bytes, sha256, rows}. Upload the three files to
side/datasets/maths/<version>/ and pin the version and the manifest's sha256 in stages.py. Streams both files (the train
file is over 1 GB): memory stays flat. Stdlib only.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from datetime import timezone


QUESTION_ID_KEY = "task_id"
FILES = ("train.jsonl", "test.jsonl")


class FreezeError(ValueError):
    pass


def _rows(path: str):
    """Each row's raw bytes from a JSON array written one row per line ('[{...},\\n{...},\\n...{...}]')."""
    started = ended = False
    with open(path, "rb") as f:
        for raw in f:
            line = raw.rstrip(b"\r\n")
            if not line.strip():
                continue
            if ended:
                raise FreezeError(f"{path}: data after the closing ]")
            if not started:
                if not line.startswith(b"["):
                    raise FreezeError(f"{path}: not a JSON array")
                line, started = line[1:], True
            if line.endswith(b"]"):
                line, ended = line[:-1], True
            if line.endswith(b","):
                line = line[:-1]
            if line.strip():
                yield line
    if not ended:
        raise FreezeError(f"{path}: no closing ]")


def _question_id(row: dict) -> str | None:
    extra = row.get("extra")
    if isinstance(extra, str):
        extra = json.loads(extra)
    value = extra.get(QUESTION_ID_KEY) if isinstance(extra, dict) else None
    return str(value) if value is not None else None


def _list_len(value) -> int:
    if isinstance(value, str):
        value = json.loads(value)
    return len(value or [])


def freeze_file(src: str, dst: str, seen: set[str]) -> dict:
    """Write src's rows to dst as JSON lines (bytes unchanged); adds their ids to seen. Raises FreezeError on a row that is
    not an object, has no question id, or repeats an id (in this file or the other)."""
    digest, size, rows, rollouts, sft = hashlib.sha256(), 0, 0, 0, 0
    with open(dst, "wb") as out:
        for line in _rows(src):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise FreezeError(f"{src}: row {rows + 1} is not an object")
            qid = _question_id(row)
            if qid is None:
                raise FreezeError(f"{src}: row {rows + 1} has no extra.{QUESTION_ID_KEY}")
            if qid in seen:
                raise FreezeError(f"{src}: question {qid} repeats")
            seen.add(qid)
            rollouts += _list_len(row.get("rollouts"))
            sft += _list_len(row.get("sft"))
            data = line + b"\n"
            out.write(data)
            digest.update(data)
            size += len(data)
            rows += 1
    return {"sha256": digest.hexdigest(), "bytes": size, "rows": rows, "rollouts": rollouts, "sft": sft}


def manifest(build: dict, version: str, built_at: str, stats: dict[str, dict], questions: int, note: str = "") -> dict:
    train, test = stats["train.jsonl"], stats["test.jsonl"]
    note = f" ({note})" if note else ""
    return {
        "schema_version": 1,
        "stage": "maths",
        "version": version,
        "built_at": built_at,
        "description": f"Frozen copy of the content service's Affine GRPO build {build['build_id']}{note}. Rows unchanged: "
        "one JSON object per line, as in the build's JSON-array files. train: prompt, extra (JSON string: answer, "
        "task_id), rollouts (list of {output, reward, round}), sft; test: the build's eligible test pool, prompt and extra. "
        "Question id: extra.task_id. No task_id is in both files.",
        "source": {"kind": "affine_grpo_build", **build},
        "question_id_key": QUESTION_ID_KEY,
        "counts": {
            "train_rows": train["rows"],
            "test_rows": test["rows"],
            "questions": questions,
            "train_rollouts": train["rollouts"],
            "train_sft": train["sft"],
            "train_test_overlap": 0,
        },
        "files": {name: {key: stats[name][key] for key in ("sha256", "bytes", "rows")} for name in FILES},
    }


def freeze(train: str, test: str, out: str, build: dict, version: str, built_at: str, note: str = "") -> tuple[dict, str]:
    """(manifest, its sha256) of the frozen set written to out."""
    os.makedirs(out, exist_ok=True)
    seen: set[str] = set()
    stats = {"train.jsonl": freeze_file(train, os.path.join(out, "train.jsonl"), seen)}
    stats["test.jsonl"] = freeze_file(test, os.path.join(out, "test.jsonl"), seen)  # an id in both files repeats: raises
    for name, source in (("train.jsonl", "train_file"), ("test.jsonl", "test_file")):
        expected = (build.get(source) or {}).get("rows")
        if expected is not None and expected != stats[name]["rows"]:
            raise FreezeError(f"{name}: {stats[name]['rows']} rows, the build reports {expected}")
    data = manifest(build, version, built_at, stats, len(seen), note)
    raw = (json.dumps(data, indent=2) + "\n").encode()
    with open(os.path.join(out, "manifest.json"), "wb") as f:
        f.write(raw)
    return data, hashlib.sha256(raw).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", required=True, help="the build's train file (JSON array)")
    parser.add_argument("--test", required=True, help="the build's test file (JSON array)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--version", required=True, help="the stage set's version, e.g. 2027-01-01")
    parser.add_argument("--build-json", required=True, help="the build's metadata (no urls), see the module doc")
    parser.add_argument("--built-at", default=None, help="manifest built_at (default: now, UTC)")
    parser.add_argument("--note", default="", help="why this build, put after its id in the manifest's description")
    args = parser.parse_args(argv)
    with open(args.build_json) as f:
        build = json.load(f)
    built_at = args.built_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data, sha256 = freeze(args.train, args.test, args.out, build, args.version, built_at, args.note)
    print(json.dumps({"files": data["files"], "counts": data["counts"], "manifest_sha256": sha256}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
