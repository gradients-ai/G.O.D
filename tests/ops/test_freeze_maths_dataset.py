import hashlib
import json

import pytest

from ops.tools.side_tournament import freeze_maths_dataset as freeze


def _array(path, rows):
    lines = [json.dumps(row) for row in rows]
    path.write_text("[" + ",\n".join(lines) + "]\n")
    return str(path), lines


def _row(qid, rollouts=()):
    return {"prompt": f"p{qid}", "extra": json.dumps({"task_id": qid, "answer": "1"}), "rollouts": list(rollouts), "sft": []}


def test_rows_are_copied_unchanged_and_the_manifest_hashes_them(tmp_path):
    train, train_lines = _array(tmp_path / "train.json", [_row("a", [{"output": "x"}]), _row("b")])
    test, test_lines = _array(tmp_path / "test.json", [{"prompt": "pc", "extra": json.dumps({"task_id": "c"})}])
    out = tmp_path / "out"
    build = {"build_id": 8, "train_file": {"rows": 2}, "test_file": {"rows": 1}}

    data, sha = freeze.freeze(train, test, str(out), build, "v1", "2027-01-01T00:00:00Z")

    assert (out / "train.jsonl").read_text().splitlines() == train_lines
    assert (out / "test.jsonl").read_text().splitlines() == test_lines
    assert hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest() == sha
    for name in freeze.FILES:
        assert data["files"][name]["sha256"] == hashlib.sha256((out / name).read_bytes()).hexdigest()
    assert data["counts"]["train_rows"] == 2 and data["counts"]["test_rows"] == 1 and data["counts"]["train_rollouts"] == 1
    assert data["source"]["build_id"] == 8


def test_a_question_in_both_files_or_a_row_count_mismatch_fails(tmp_path):
    train, _ = _array(tmp_path / "train.json", [_row("a")])
    test, _ = _array(tmp_path / "test.json", [_row("a")])
    with pytest.raises(freeze.FreezeError, match="repeats"):
        freeze.freeze(train, test, str(tmp_path / "o1"), {"build_id": 8}, "v1", "t")
    test, _ = _array(tmp_path / "test2.json", [_row("b")])
    with pytest.raises(freeze.FreezeError, match="build reports 5"):
        freeze.freeze(train, test, str(tmp_path / "o2"), {"build_id": 8, "train_file": {"rows": 5}}, "v1", "t")
