"""merge_stage_pool: a stage's train.jsonl + test.jsonl become one pool.jsonl (test rows first, first row per id)."""

import hashlib
import json

import pytest

from ops.tools.side_tournament import merge_stage_pool


def _row(qid: str, tag: str, rollouts: bool = False) -> dict:
    row = {"prompt": f"{tag} {qid}", "extra": json.dumps({"task_id": qid, "answer": "1"})}
    if rollouts:
        row |= {"rollouts": [{"output": "1", "reward": 1.0, "round": 1}], "sft": []}
    return row


def _write(path, rows) -> str:
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def src(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    train = _write(src / "train.jsonl", [_row(f"t{i}", "train", rollouts=True) for i in range(5)] + [_row("e1", "train")])
    test = _write(src / "test.jsonl", [_row("e0", "test"), _row("e1", "test"), _row("e2", "test")])
    old = {
        "schema_version": 1,
        "stage": "maths",
        "version": "2027-01-01",
        "counts": {"train_rows": 6, "test_rows": 3},
        "files": {"train.jsonl": {"sha256": train, "bytes": 1}, "test.jsonl": {"sha256": test, "bytes": 1}},
    }
    raw = (json.dumps(old, indent=2) + "\n").encode()
    (src / "manifest.json").write_bytes(raw)
    return src, hashlib.sha256(raw).hexdigest()


def test_the_pool_file_holds_test_rows_first_then_train_rows_once_per_id(src, tmp_path):
    path, old_sha256 = src
    out = tmp_path / "out"
    manifest, sha256 = merge_stage_pool.merge("maths", str(path), str(out), "2027-01-02", "T", "task_id", old_sha256)

    lines = (out / "pool.jsonl").read_bytes().splitlines(keepends=True)
    ids = [json.loads(json.loads(line)["extra"])["task_id"] for line in lines]
    assert ids == ["e0", "e1", "e2", "t0", "t1", "t2", "t3", "t4"]
    assert json.loads(lines[1])["prompt"] == "test e1"  # the test row wins a repeated id
    assert lines[0] == (json.dumps(_row("e0", "test")) + "\n").encode()  # bytes unchanged
    assert manifest["counts"]["pool"] == {"rows": 8, "from_test": 3, "from_train": 5, "duplicates_dropped": 1}
    assert manifest["counts"]["train_rows"] == 6  # the old counts stay
    pool = manifest["files"]["pool.jsonl"]
    assert list(manifest["files"]) == ["pool.jsonl"]
    assert pool["sha256"] == hashlib.sha256((out / "pool.jsonl").read_bytes()).hexdigest() and pool["rows"] == 8
    assert pool["bytes"] == (out / "pool.jsonl").stat().st_size
    assert manifest["version"] == "2027-01-02" and manifest["built_at"] == "T"
    assert manifest["merged_from"]["version"] == "2027-01-01" and manifest["merged_from"]["manifest_sha256"] == old_sha256
    raw = (out / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha256 and json.loads(raw) == manifest


def test_the_pool_file_loads_as_one_dataset_with_the_training_columns(src, tmp_path):
    from datasets import load_dataset

    path, _ = src
    out = tmp_path / "out"
    merge_stage_pool.merge("maths", str(path), str(out), "v", "T", "task_id")
    ds = load_dataset("json", data_files=str(out / "pool.jsonl"), split="train", cache_dir=str(tmp_path / "cache"))
    assert len(ds) == 8 and ds[0]["rollouts"] is None and ds[-1]["rollouts"][0]["output"] == "1"


def test_a_source_file_or_manifest_not_the_pinned_one_is_refused(src, tmp_path):
    path, old_sha256 = src
    with pytest.raises(merge_stage_pool.MergeError, match="manifest.json"):
        merge_stage_pool.merge("maths", str(path), str(tmp_path / "a"), "v", "T", "task_id", "0" * 64)
    (path / "test.jsonl").write_bytes(b"{}\n")
    with pytest.raises(merge_stage_pool.MergeError, match="test.jsonl"):
        merge_stage_pool.merge("maths", str(path), str(tmp_path / "b"), "v", "T", "task_id", old_sha256)


def test_a_row_without_its_id_is_an_error(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    files = {
        "train.jsonl": _write(src / "train.jsonl", [{"prompt": "p", "extra": "{}"}]),
        "test.jsonl": _write(src / "test.jsonl", []),
    }
    manifest = {"files": {name: {"sha256": sha} for name, sha in files.items()}}
    (src / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(merge_stage_pool.MergeError, match="no extra.id"):
        merge_stage_pool.merge("if", str(src), str(tmp_path / "out"), "v", "T", "id")
    assert merge_stage_pool.main(["--stage", "if", "--src", str(src), "--out", str(tmp_path / "o"), "--version", "v"]) == 1
