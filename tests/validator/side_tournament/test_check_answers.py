import os

from ops.tools.side_tournament import check_answers

from .repo_fixtures import commit_all
from .repo_fixtures import write_answers


ROWS = [{"id": "q1", "completion": "x"}, {"id": "q2", "completion": "y"}]
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 9\n"


def test_prints_rows_and_sizes_per_stage_and_the_total(tmp_path, capsys):
    write_answers(tmp_path, "if", "a.json", ROWS)
    write_answers(tmp_path, "if", "b.json", ROWS[:1])
    write_answers(tmp_path, "code", "a.json", ROWS)
    assert check_answers.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "if: 3 of 100,000 rows in 2 file(s) (a.json, b.json)" in out
    assert "maths: no files (played without answers)" in out
    assert "code: 2 of 100,000 rows in 1 file(s)" in out
    assert "of 1,073,741,824 bytes (1,024.0 MiB)" in out  # the stage cap
    assert "total: " in out and "of 2,147,483,648 bytes (2,048.0 MiB)" in out  # the entry cap
    assert out.strip().endswith("OK")


def test_an_empty_repo_is_fine_and_plays_without_answers(tmp_path, capsys):
    assert check_answers.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out.count("no files") == 3


def test_bad_rows_fail(tmp_path, capsys):
    write_answers(tmp_path, "maths", "a.json", [{"id": "q1", "completion": "x"}, {"id": 3}])
    assert check_answers.main([str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "maths: 1 rows are not" in err and "answers/maths/a.json row 1" in err


def test_an_lfs_pointer_fails_with_its_reason(tmp_path, capsys):
    write_answers(tmp_path, "if", "a.json", LFS_POINTER)
    assert check_answers.main([str(tmp_path)]) == 1
    assert "answers/if/a.json is a Git LFS pointer" in capsys.readouterr().out


def test_a_symlink_out_of_the_repo_fails(tmp_path, capsys):
    outside = tmp_path / "outside.json"
    write_answers(tmp_path, "x", "o.json", ROWS)
    os.rename(tmp_path / "answers" / "x" / "o.json", outside)
    repo = tmp_path / "repo"
    (repo / "answers" / "code").mkdir(parents=True)
    os.symlink(outside, repo / "answers" / "code" / "a.json")
    assert check_answers.main([str(repo)]) == 1
    assert "symlink out of the repository" in capsys.readouterr().out


def test_not_a_list_or_json_fails(tmp_path, capsys):
    write_answers(tmp_path, "if", "a.json", '{"a": 1}')
    write_answers(tmp_path, "maths", "a.json", "nope")
    assert check_answers.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "if: REJECTED" in out and "maths: REJECTED" in out


def test_the_stage_and_entry_caps_fail(tmp_path, capsys, monkeypatch):
    write_answers(tmp_path, "if", "a.json", ROWS)
    write_answers(tmp_path, "code", "a.json", ROWS)
    real = check_answers.repo_answers.list_answers
    monkeypatch.setattr(check_answers.repo_answers, "list_answers", lambda root: real(root, max_entry_bytes=10))
    assert check_answers.main([str(tmp_path)]) == 1
    assert "per entry" in capsys.readouterr().err
    monkeypatch.setattr(check_answers.repo_answers, "list_answers", lambda root: real(root, max_stage_bytes=10))
    assert check_answers.main([str(tmp_path)]) == 1
    assert "per stage" in capsys.readouterr().out


def test_a_file_over_githubs_limit_fails(tmp_path, capsys, monkeypatch):
    write_answers(tmp_path, "if", "a.json", ROWS)
    monkeypatch.setattr(check_answers, "GITHUB_FILE_LIMIT_BYTES", 10)
    assert check_answers.main([str(tmp_path)]) == 1
    assert "GitHub refuses files over 100 MB" in capsys.readouterr().err


def test_uncommitted_answers_are_a_problem(tmp_path, capsys):
    write_answers(tmp_path, "if", "a.json", ROWS)
    commit_all(tmp_path)
    assert check_answers.main([str(tmp_path)]) == 0
    capsys.readouterr()
    write_answers(tmp_path, "if", "b.json", ROWS)
    assert check_answers.main([str(tmp_path)]) == 1
    assert "not committed: answers/if/b.json" in capsys.readouterr().err


def test_a_missing_repo_fails(tmp_path, capsys):
    assert check_answers.main([str(tmp_path / "nope")]) == 1
