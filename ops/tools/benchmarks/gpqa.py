"""GPQA (round 1's MCQ term source, beside MMLU-Pro; not a crown benchmark): 4-option graduate-level multiple choice.

The extended set (cst.GPQA_FILE, 546 questions) is gated on the hub and asks that its items are not put online in plain
text, so the validator never downloads it at runtime: it reads a local copy (the path in env cst.GPQA_PATH_ENV) and
refuses it unless its sha256 is cst.GPQA_SHA256 (the file of cst.GPQA_REVISION). A missing or different file raises
GpqaUnavailableError, which holds the term (gates: retried, then parked), never scores it 0.

Fetch the pinned file once with an account that accepted the terms, and keep it out of git and of any public bucket:

    python -c "from huggingface_hub import hf_hub_download as d; print(d('Idavidrein/gpqa', 'gpqa_extended.csv', \\
        repo_type='dataset', revision='83022cefff930aea54f654c0b282e74b9eeda5c6', local_dir='/data/gpqa'))"
    export SIDE_GPQA_PATH=/data/gpqa/gpqa_extended.csv

An item's options are stored with the correct one first (data["options"], data["answer"] "A"); the MCQ term shuffles
them per week (gates.build_mcq_term_set), so item.prompt is never what a round shows. Stdlib only.
"""

import csv
import hashlib
import os

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.mmlu_pro import format_prompt


class GpqaUnavailableError(RuntimeError):
    """The pinned GPQA file is not configured, missing or not the pinned file."""


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def item_from_row(row: dict) -> BenchmarkItem | None:
    """An item from a GPQA CSV row (Record ID, Question, Correct Answer, Incorrect Answer 1-3, High-level domain); None
    for a row with an empty field or two equal options (4 rows of the pinned file: their letter would be ambiguous)."""
    question = str(row.get("Question") or "").strip()
    correct = str(row.get("Correct Answer") or "").strip()
    wrong = [str(row.get(f"Incorrect Answer {i}") or "").strip() for i in (1, 2, 3)]
    record = str(row.get("Record ID") or "").strip()
    if not question or not record or not correct or not all(wrong) or len({correct, *wrong}) != 4:
        return None
    options = [correct, *wrong]
    domain = str(row.get("High-level domain") or "").strip() or None
    return BenchmarkItem(
        id=f"gpqa-{record}",
        prompt=format_prompt(question, options, domain),
        data={"question": question, "options": options, "answer": "A", "n_options": 4, "category": domain},
    )


def check_file(path: str | None = None, sha256: str = cst.GPQA_SHA256) -> str:
    """The path of the pinned local GPQA file (path, else env cst.GPQA_PATH_ENV); GpqaUnavailableError when no path is
    set, the file is missing or its sha256 is not the pinned one. The pool draw runs it as a preflight when GPQA is the
    harder source (driver.check_term_sources)."""
    path = path or os.getenv(cst.GPQA_PATH_ENV, "").strip()
    if not path:
        raise GpqaUnavailableError(
            f"GPQA is not configured: set {cst.GPQA_PATH_ENV} to a local copy of {cst.GPQA_DATASET} {cst.GPQA_FILE} "
            f"@{cst.GPQA_REVISION} (gated: fetch it with an account that accepted its terms)"
        )
    if not os.path.isfile(path):
        raise GpqaUnavailableError(f"GPQA file {path} ({cst.GPQA_PATH_ENV}) does not exist")
    found = _sha256(path)
    if found != sha256:
        raise GpqaUnavailableError(f"GPQA file {path} has sha256 {found}, not the pinned {sha256} ({cst.GPQA_REVISION})")
    return path


def load_items(path: str | None = None, sha256: str = cst.GPQA_SHA256) -> list[BenchmarkItem]:
    """Every item of the pinned local GPQA file (check_file). Raises GpqaUnavailableError when no path is set, the file
    is missing or its sha256 is not the pinned one. Rows item_from_row refuses are left out (the pinned file gives
    cst.GPQA_ITEMS items)."""
    path = check_file(path, sha256)
    with open(path, newline="", encoding="utf-8") as f:
        items = [item for item in map(item_from_row, csv.DictReader(f)) if item is not None]
    if len({item.id for item in items}) != len(items):
        raise GpqaUnavailableError(f"GPQA file {path} repeats a Record ID")
    return items
