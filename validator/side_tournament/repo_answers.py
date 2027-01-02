"""A Cascade entry's answers files, read from the miner's training repo at the commit it entered with.

MINER-FACING layout (decision of 2027-01-01): answers/<stage>/*.json in the repo, for stage if, maths and code. A stage may
have several files (each under GitHub's 100 MB per-file limit); they are read in name order and their rows concatenated.
A stage with no file has no answers (it is played without). Caps: clean.MAX_ANSWERS_BYTES and clean.MAX_ANSWERS_ROWS per
stage (the files' total) and MAX_ENTRY_ANSWERS_BYTES for the whole entry. Git LFS is not supported: an LFS pointer file
rejects its stage. A file (or directory) that is a symlink resolving outside the repository rejects its stage. Only
*.json files directly in answers/<stage>/ count; anything else there is ignored.

The validator (reveal.reveal_entry_answers) and the miner CLI (ops/tools/side_tournament/check_answers.py) share
list_answers and read_stage, so a repo that passes the CLI reads the same way after the deadline. Files are streamed
(prep_worker.iter_json_list) and the stage's rows written to one JSON list file piece by piece: memory is one row at a
time, never a whole file.
"""

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

from core.git import build_authenticated_git_url
from core.git import git_subprocess_env
from core.git import sanitize_git_text
from core.git import validate_commit_hash
from core.git import validate_github_repo_url
from validator.side_tournament import clean
from validator.side_tournament import stages
from validator.side_tournament.prep_worker import iter_json_list


ANSWERS_DIR = "answers"
# MINER-FACING: at most this much answers data per entry, all stages together (WanderingWeights, 2027-01-01).
MAX_ENTRY_ANSWERS_BYTES = 2 * 1024 * 1024 * 1024
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
GIT_TIMEOUT_SECONDS = 1800
HASH_CHUNK_BYTES = 1 << 20
# Git LFS smudge and clean turned off for the checkout: an LFS file stays its pointer, which read_stage rejects.
_NO_LFS = ["-c", "filter.lfs.smudge=", "-c", "filter.lfs.clean=", "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false"]


class RepoFetchError(RuntimeError):
    """The repo could not be fetched at the commit (network, access, a commit that is not there)."""


@dataclass
class StageListing:
    """The files of one stage: repo-relative names and sizes in name order, or why the stage is rejected."""

    stage: str
    files: list[tuple[str, Path, int]] = field(default_factory=list)  # (answers/<stage>/name.json, resolved path, bytes)
    rejected_reason: str | None = None

    @property
    def total_bytes(self) -> int:
        return sum(size for _, _, size in self.files)


@dataclass
class EntryListing:
    stages: dict[str, StageListing]  # only the stages that have files (or a reason)
    rejected_reason: str | None = None  # the entry's answers are over MAX_ENTRY_ANSWERS_BYTES

    @property
    def total_bytes(self) -> int:
        return sum(item.total_bytes for item in self.stages.values())


@dataclass
class StageRead:
    """One stage read: rows written, the sha256 of the source files' bytes (name order), and the rows without the
    {"id": str, "completion": str} form (kept: clean drops them)."""

    rows: int = 0
    bad_rows: int = 0
    sha256: str = ""
    bad_examples: list[str] = field(default_factory=list)


class StageRejected(ValueError):
    """The stage's files cannot be used; the message is the stored reason."""


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def list_stage(repo_root: str | Path, stage: str, max_bytes: int = clean.MAX_ANSWERS_BYTES) -> StageListing | None:
    """The stage's answers files; None when it has none. A symlink out of the repo or a stage over max_bytes gives a
    listing with rejected_reason."""
    root = Path(repo_root).resolve()
    rel_dir = f"{ANSWERS_DIR}/{stage}"
    folder = Path(repo_root) / ANSWERS_DIR / stage
    if not folder.exists() and not folder.is_symlink():
        return None
    listing = StageListing(stage=stage)
    if not _inside(folder.resolve(), root):
        listing.rejected_reason = f"{rel_dir} is a symlink out of the repository"
        return listing
    if not folder.is_dir():
        return None
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        if not entry.name.endswith(".json"):
            continue
        rel = f"{rel_dir}/{entry.name}"
        resolved = entry.resolve()
        if not _inside(resolved, root):
            listing.rejected_reason = f"{rel} is a symlink out of the repository"
            return listing
        if not resolved.is_file():
            continue
        listing.files.append((rel, resolved, resolved.stat().st_size))
    if not listing.files:
        return None
    if listing.total_bytes > max_bytes:
        listing.rejected_reason = (
            f"{rel_dir} holds {listing.total_bytes} bytes of answers, over the cap of {max_bytes} bytes per stage"
        )
    return listing


def list_answers(
    repo_root: str | Path,
    max_stage_bytes: int = clean.MAX_ANSWERS_BYTES,
    max_entry_bytes: int = MAX_ENTRY_ANSWERS_BYTES,
) -> EntryListing:
    """Every stage's listing (cascade order; stages without files left out) and the entry cap."""
    found = {}
    for item in stages.CASCADE:
        listing = list_stage(repo_root, item.stage.value, max_stage_bytes)
        if listing is not None:
            found[item.stage.value] = listing
    entry = EntryListing(stages=found)
    if entry.total_bytes > max_entry_bytes:
        entry.rejected_reason = (
            f"{ANSWERS_DIR}/ holds {entry.total_bytes} bytes of answers in total, over the cap of {max_entry_bytes} bytes "
            "per entry"
        )
    return entry


def _check_file_bytes(rel: str, path: Path, digest) -> None:
    """Hash the file into digest; StageRejected for an LFS pointer."""
    with open(path, "rb") as handle:
        head = handle.read(len(LFS_POINTER_PREFIX))
        if head == LFS_POINTER_PREFIX:
            raise StageRejected(f"{rel} is a Git LFS pointer: Git LFS is not supported, commit the file itself")
        digest.update(head)
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)


def _is_answer_row(row) -> bool:
    return (
        isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and isinstance(row.get("completion"), str)
        and (clean.SCORE_KEY not in row or clean.valid_score(row[clean.SCORE_KEY]))
    )


def read_stage(
    listing: StageListing, out_path: str | None = None, max_examples: int = 20, max_rows: int = clean.MAX_ANSWERS_ROWS
) -> StageRead:
    """Stream the stage's files, in name order, into out_path as one JSON list (None: only check). StageRejected when
    the listing is rejected, a file is an LFS pointer, not UTF-8 or not a JSON list, the stage has more than max_rows
    rows (reading stops at the first row over), or no row has the answers form."""
    if listing.rejected_reason:
        raise StageRejected(listing.rejected_reason)
    result = StageRead()
    digest = hashlib.sha256()
    out = open(out_path, "w", encoding="utf-8") if out_path else None
    try:
        if out:
            out.write("[")
        for rel, path, _ in listing.files:
            _check_file_bytes(rel, path, digest)
            try:
                for index, row in enumerate(iter_json_list(str(path), max_bytes=clean.MAX_ANSWERS_BYTES)):
                    if result.rows >= max_rows:
                        raise StageRejected(f"{ANSWERS_DIR}/{listing.stage} {clean.too_many_rows_reason(max_rows)}")
                    if not _is_answer_row(row):
                        result.bad_rows += 1
                        if len(result.bad_examples) < max_examples:
                            result.bad_examples.append(
                                f"{rel} row {index}: must be an object with string fields 'id' and 'completion' "
                                "(and a finite number 'score' up to 1e9, if any)"
                            )
                    if out:
                        text = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        try:
                            out.write(("," if result.rows else "") + text)
                        except UnicodeEncodeError as e:  # a lone surrogate (a "\ud800" escape): no UTF-8 text holds it
                            raise StageRejected(f"{rel} row {index}: not valid Unicode text ({e.reason})") from e
                    result.rows += 1
            except clean.AnswersFormatError as e:
                raise StageRejected(f"{rel}: {e}") from e
        if out:
            out.write("]")
    finally:
        if out:
            out.close()
    if result.rows and result.bad_rows == result.rows:
        raise StageRejected(f"{ANSWERS_DIR}/{listing.stage}: no row has the form {{'id': str, 'completion': str}}")
    result.sha256 = digest.hexdigest()
    return result


def _git(args: list[str], cwd: str, token: str | None) -> None:
    env = {**git_subprocess_env(), "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run(
        ["git", "-c", "credential.helper=", *_NO_LFS, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
    )
    if proc.returncode != 0:
        raise RepoFetchError(sanitize_git_text(f"git {args[0]} failed: {proc.stderr.strip()[-500:]}", token))


def fetch_repo_at_commit(repo: str, commit: str, github_token: str | None, dest: str) -> None:
    """Check out `commit` of the miner's repo (the one recorded at enrolment) into dest, without history and without Git
    LFS. RepoFetchError when it cannot."""
    try:
        repo = validate_github_repo_url(repo)
        commit = validate_commit_hash(commit)
    except ValueError as e:
        raise RepoFetchError(str(e)) from e
    os.makedirs(dest, exist_ok=True)
    _git(["init", "-q"], dest, github_token)
    _git(["fetch", "-q", "--depth", "1", "--", build_authenticated_git_url(repo, github_token), commit], dest, github_token)
    _git(["checkout", "-q", "--detach", "FETCH_HEAD"], dest, github_token)
