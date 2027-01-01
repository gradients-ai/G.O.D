import hashlib
import json

from ops.tools.side_tournament import check_answers


def _write(tmp_path, payload):
    p = tmp_path / "a.json"
    p.write_bytes(payload if isinstance(payload, bytes) else json.dumps(payload).encode())
    return str(p)


def test_valid_file_prints_hash(tmp_path, capsys):
    rows = [{"id": "q1", "completion": "x"}, {"id": "q2", "completion": "y"}]
    path = _write(tmp_path, rows)
    assert check_answers.main([path]) == 0
    out = capsys.readouterr().out
    assert "rows: 2" in out
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() in out


def test_bad_rows_fail(tmp_path, capsys):
    path = _write(tmp_path, [{"id": "q1", "completion": "x"}, {"id": 3}])
    assert check_answers.main([path]) == 1
    assert "row 1" in capsys.readouterr().err


def test_several_rows_per_id_pass(tmp_path, capsys):
    path = _write(tmp_path, [{"id": "q1", "completion": "x"}, {"id": "q1", "completion": "y"}])
    assert check_answers.main([path]) == 0
    assert "rows: 2" in capsys.readouterr().out


def test_not_a_list_or_json(tmp_path, capsys):
    assert check_answers.main([_write(tmp_path, {"a": 1})]) == 1
    assert check_answers.main([_write(tmp_path, b"nope")]) == 1


def test_the_hint_names_the_per_stage_env_vars(tmp_path, capsys):
    path = _write(tmp_path, [{"id": "q1", "completion": "x"}])
    assert check_answers.main([path, "--stage", "maths"]) == 0
    out = capsys.readouterr().out
    assert "MINER_ANSWERS_SHA256_MATHS" in out and "MINER_ANSWERS_URL_MATHS" in out
    assert check_answers.main([path]) == 0
    out = capsys.readouterr().out
    assert "MINER_ANSWERS_SHA256_<STAGE>" in out and "MINER_ANSWERS_URL_<STAGE>" in out
    assert "MINER_ANSWERS_SHA256," not in out and "MINER_ANSWERS_SHA256 " not in out
