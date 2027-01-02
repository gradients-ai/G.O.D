import json
import os

import pytest

from validator.side_tournament import repo_answers
from validator.side_tournament.repo_answers import StageRejected

from .repo_fixtures import commit_all
from .repo_fixtures import write_answers


LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 123\n"


def _rows(prefix, n):
    return [{"id": f"{prefix}{i}", "completion": f"answer {i}"} for i in range(n)]


def test_a_stage_without_files_has_no_answers(tmp_path):
    (tmp_path / "train.py").write_text("x")
    (tmp_path / "answers" / "if").mkdir(parents=True)
    (tmp_path / "answers" / "if" / "notes.txt").write_text("not json")
    listing = repo_answers.list_answers(tmp_path)
    assert listing.stages == {} and listing.rejected_reason is None


def test_several_files_of_a_stage_are_concatenated_in_name_order(tmp_path):
    write_answers(tmp_path, "maths", "b.json", _rows("b", 2))
    write_answers(tmp_path, "maths", "a.json", _rows("a", 3))
    write_answers(tmp_path, "maths", "sub/c.json", _rows("c", 1))  # not directly in answers/maths: ignored
    listing = repo_answers.list_answers(tmp_path)
    assert list(listing.stages) == ["maths"]
    assert [rel for rel, _, _ in listing.stages["maths"].files] == ["answers/maths/a.json", "answers/maths/b.json"]
    out = tmp_path / "out.json"
    read = repo_answers.read_stage(listing.stages["maths"], str(out))
    rows = json.loads(out.read_text())
    assert read.rows == 5 and [r["id"] for r in rows] == ["a0", "a1", "a2", "b0", "b1"]
    assert len(read.sha256) == 64 and read.bad_rows == 0


def test_stages_are_listed_in_cascade_order(tmp_path):
    for stage in ("code", "if", "maths"):
        write_answers(tmp_path, stage, "x.json", _rows(stage, 1))
    assert list(repo_answers.list_answers(tmp_path).stages) == ["if", "maths", "code"]


def test_an_lfs_pointer_rejects_its_stage_with_a_clear_reason(tmp_path):
    write_answers(tmp_path, "if", "a.json", _rows("a", 1))
    write_answers(tmp_path, "if", "b.json", LFS_POINTER)
    listing = repo_answers.list_answers(tmp_path)
    with pytest.raises(StageRejected, match="answers/if/b.json is a Git LFS pointer"):
        repo_answers.read_stage(listing.stages["if"])


def test_a_symlink_out_of_the_repo_rejects_its_stage(tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_rows("o", 1)))
    repo = tmp_path / "repo"
    (repo / "answers" / "code").mkdir(parents=True)
    os.symlink(outside, repo / "answers" / "code" / "a.json")
    listing = repo_answers.list_answers(repo)
    assert "answers/code/a.json is a symlink out of the repository" == listing.stages["code"].rejected_reason
    with pytest.raises(StageRejected, match="symlink out of the repository"):
        repo_answers.read_stage(listing.stages["code"])


def test_a_stage_directory_symlinked_out_of_the_repo_is_rejected(tmp_path):
    outside = tmp_path / "elsewhere"
    write_answers(outside, "if", "a.json", _rows("a", 1))
    repo = tmp_path / "repo"
    (repo / "answers").mkdir(parents=True)
    os.symlink(outside / "answers" / "if", repo / "answers" / "if")
    assert "answers/if is a symlink out of the repository" == repo_answers.list_answers(repo).stages["if"].rejected_reason


def test_a_symlink_inside_the_repo_is_read(tmp_path):
    write_answers(tmp_path, "if", "real.json.txt", _rows("a", 2))
    os.symlink(tmp_path / "answers" / "if" / "real.json.txt", tmp_path / "answers" / "if" / "a.json")
    assert repo_answers.read_stage(repo_answers.list_answers(tmp_path).stages["if"]).rows == 2


def test_the_stage_cap_counts_the_files_together(tmp_path):
    write_answers(tmp_path, "maths", "a.json", _rows("a", 3))
    write_answers(tmp_path, "maths", "b.json", _rows("b", 3))
    total = sum(p.stat().st_size for p in (tmp_path / "answers" / "maths").iterdir())
    assert repo_answers.list_stage(tmp_path, "maths", max_bytes=total).rejected_reason is None
    reason = repo_answers.list_stage(tmp_path, "maths", max_bytes=total - 1).rejected_reason
    assert reason == f"answers/maths holds {total} bytes of answers, over the cap of {total - 1} bytes per stage"


def test_the_entry_cap_counts_every_stage(tmp_path):
    write_answers(tmp_path, "if", "a.json", _rows("a", 3))
    write_answers(tmp_path, "code", "a.json", _rows("c", 3))
    total = sum(p.stat().st_size for p in (tmp_path / "answers").rglob("*.json"))
    assert repo_answers.list_answers(tmp_path, max_entry_bytes=total).rejected_reason is None
    reason = repo_answers.list_answers(tmp_path, max_entry_bytes=total - 1).rejected_reason
    assert reason.startswith(f"answers/ holds {total} bytes of answers in total, over the cap of {total - 1}")


def test_the_caps_are_one_gib_per_stage_and_two_gib_per_entry():
    assert repo_answers.clean.MAX_ANSWERS_BYTES == 1 << 30
    assert repo_answers.MAX_ENTRY_ANSWERS_BYTES == 2 << 30


def test_an_integer_of_5000_digits_reads_as_null_and_as_a_score_makes_a_bad_row(tmp_path):
    """R14: a number that is not a bounded score is never parsed; it reads as null."""
    big = "9" * 5000
    content = f'[{{"id": "a1", "completion": "x", "n": {big}}}, {{"id": "a2", "completion": "y", "score": {big}}}]'
    write_answers(tmp_path, "if", "a.json", content)
    out = tmp_path / "out.json"
    read = repo_answers.read_stage(repo_answers.list_answers(tmp_path).stages["if"], str(out))
    assert read.rows == 2 and read.bad_rows == 1
    written = json.loads(out.read_text())
    assert written == [{"id": "a1", "completion": "x", "n": None}, {"id": "a2", "completion": "y", "score": None}]


@pytest.mark.parametrize(
    "content, reason",
    [
        ("not json", "answers/if/a.json: answers file must be a JSON list"),
        ('[{"id": "x", "completion": "y"}', "answers/if/a.json: answers file is not valid JSON"),
        ('{"id": "x"}', "answers/if/a.json: answers file must be a JSON list"),
        ('[{"id": 1}]', "no row has the form"),
    ],
)
def test_a_file_that_is_not_an_answers_list_rejects_its_stage(tmp_path, content, reason):
    write_answers(tmp_path, "if", "a.json", content)
    with pytest.raises(StageRejected, match=reason):
        repo_answers.read_stage(repo_answers.list_answers(tmp_path).stages["if"])


def test_bad_rows_beside_good_ones_are_counted_and_kept_for_clean_to_drop(tmp_path):
    write_answers(tmp_path, "if", "a.json", [*_rows("a", 2), {"id": 5}, "junk"])
    read = repo_answers.read_stage(repo_answers.list_answers(tmp_path).stages["if"])
    assert (read.rows, read.bad_rows) == (4, 2) and read.bad_examples[0].startswith("answers/if/a.json row 2:")


def _local_fetch(monkeypatch, source):
    monkeypatch.setattr(repo_answers, "build_authenticated_git_url", lambda url, token: str(source))
    monkeypatch.setattr(repo_answers, "git_subprocess_env", lambda: {**os.environ, "GIT_ALLOW_PROTOCOL": "file"})


def test_fetch_checks_out_the_commit_and_leaves_lfs_files_as_pointers(monkeypatch, tmp_path):
    source = tmp_path / "source"
    write_answers(source, "if", "a.json", LFS_POINTER)
    (source / ".gitattributes").write_text("*.json filter=lfs diff=lfs merge=lfs -text\n")
    commit = commit_all(source)
    write_answers(source, "if", "later.json", _rows("l", 1))
    commit_all(source)  # a commit after the entered one is not read
    # A validator host with Git LFS installed: its filter would fail (or download) without the overrides.
    config = tmp_path / "gitconfig"
    config.write_text('[filter "lfs"]\n\tprocess = false\n\trequired = true\n\tsmudge = false\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    _local_fetch(monkeypatch, source)
    dest = tmp_path / "checkout"
    repo_answers.fetch_repo_at_commit("https://github.com/o/r", commit, None, str(dest))
    assert sorted(p.name for p in (dest / "answers" / "if").iterdir()) == ["a.json"]
    with pytest.raises(StageRejected, match="Git LFS pointer"):
        repo_answers.read_stage(repo_answers.list_answers(dest).stages["if"])


def test_fetch_of_a_missing_commit_is_a_fetch_error(monkeypatch, tmp_path):
    source = tmp_path / "source"
    write_answers(source, "if", "a.json", _rows("a", 1))
    commit_all(source)
    _local_fetch(monkeypatch, source)
    with pytest.raises(repo_answers.RepoFetchError):
        repo_answers.fetch_repo_at_commit("https://github.com/o/r", "f" * 40, None, str(tmp_path / "d"))
    with pytest.raises(repo_answers.RepoFetchError):
        repo_answers.fetch_repo_at_commit("https://example.com/o/r", "f" * 40, None, str(tmp_path / "d2"))


def test_a_stage_over_the_row_cap_is_rejected_and_read_no_further(tmp_path):
    write_answers(tmp_path, "code", "a.json", _rows("a", 3))
    write_answers(tmp_path, "code", "b.json", _rows("b", 3))
    listing = repo_answers.list_answers(tmp_path).stages["code"]
    assert repo_answers.read_stage(listing, max_rows=6).rows == 6
    with pytest.raises(StageRejected, match="answers/code holds more than 5 rows, over the cap of 5 rows per stage"):
        repo_answers.read_stage(listing, str(tmp_path / "out.json"), max_rows=5)


def test_the_row_cap_is_the_documented_one():
    from validator.side_tournament import clean

    assert clean.MAX_ANSWERS_ROWS == 100_000
    doc = open(os.path.join(os.path.dirname(__file__), "../../../docs/miner_cascade.md"), encoding="utf-8").read()
    assert "100,000 rows" in doc


def test_a_row_over_the_row_cap_rejects_its_stage_and_is_read_no_further(tmp_path):
    from validator.side_tournament import clean

    words = " ".join(f"w{i}" for i in range(clean.MAX_ANSWERS_ROW_CHARS // 6))[: clean.MAX_ANSWERS_ROW_CHARS + 10]
    write_answers(tmp_path, "maths", "a.json", _rows("a", 2) + [{"id": "a9", "completion": words}] + _rows("b", 2))
    write_answers(tmp_path, "if", "a.json", _rows("i", 2))
    listing = repo_answers.list_answers(tmp_path)
    out = tmp_path / "out.json"
    with pytest.raises(StageRejected, match="characters of JSON text per row"):
        repo_answers.read_stage(listing.stages["maths"], str(out))
    assert repo_answers.read_stage(listing.stages["if"]).rows == 2  # only that stage


@pytest.mark.parametrize(
    "content, reason",
    [
        ('[{"id": "a1", "completion": "x \\ud800 y"}]', "not valid Unicode text"),  # R14: a lone surrogate escape
    ],
    ids=["lone-surrogate"],
)
def test_a_row_that_cannot_be_read_or_written_rejects_its_stage_at_once(tmp_path, content, reason):
    """Before: a plain ValueError or UnicodeEncodeError made every reveal pass retry the entrant until the reveal grace."""
    write_answers(tmp_path, "if", "a.json", content)
    with pytest.raises(StageRejected, match=reason):
        repo_answers.read_stage(repo_answers.list_answers(tmp_path).stages["if"], str(tmp_path / "out.json"))
