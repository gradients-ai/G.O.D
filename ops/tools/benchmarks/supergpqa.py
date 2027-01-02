"""SuperGPQA (round 1's MCQ source when constants.MCQ_TERM_HARD_SOURCE is "supergpqa"; not a crown benchmark): graduate
level multiple choice with 4-10 lettered options, like MMLU-Pro's.

The file (cst.SUPERGPQA_FILE of cst.SUPERGPQA_DATASET, ODC-BY, not gated) is read from a local copy (the path in env
cst.SUPERGPQA_PATH_ENV) and refused unless its sha256 is cst.SUPERGPQA_SHA256 (the file of cst.SUPERGPQA_REVISION). The
validator never downloads it at runtime; a missing or different file raises SuperGpqaUnavailableError, which holds the
MCQ items (gates: retried, then parked), never scores them 0. Fetch it once:

    python -c "from huggingface_hub import hf_hub_download as d; print(d('m-a-p/SuperGPQA', 'SuperGPQA-all.jsonl', \\
        repo_type='dataset', revision='4430d4458112c7d4497fdcf94d7cc223313d6acf', local_dir='/data/supergpqa'))"
    export SIDE_SUPERGPQA_PATH=/data/supergpqa/SuperGPQA-all.jsonl

load_items gives every usable item (the n-gram index reads them all); the MCQ draw keeps the cst.SUPERGPQA_DIFFICULTIES
ones (draw_items). An item keeps the file's option order and gold letter (the letters are spread evenly over A-J) and is
asked with MMLU-Pro's prompt (mmlu_pro.format_prompt, the field as its category). The file is read line by line. Stdlib
only.
"""

import hashlib
import json
import os
import re

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.mmlu_pro import LETTERS
from ops.tools.benchmarks.mmlu_pro import format_prompt


class SuperGpqaUnavailableError(RuntimeError):
    """The pinned SuperGPQA file is not configured, missing or not the pinned file."""


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def question_key(text: str) -> str:
    """A question's text for the duplicate checks: casefolded, runs of non-word characters as one space."""
    return re.sub(r"\W+", " ", str(text).casefold()).strip()


def item_from_row(row: dict) -> BenchmarkItem | None:
    """An item from a SuperGPQA row (uuid, question, options, answer_letter, field, difficulty); None for a row with an
    empty field, fewer than 2 or more than 10 options, two equal options or a gold letter past its options."""
    question = str(row.get("question") or "").strip()
    uuid = str(row.get("uuid") or "").strip()
    options = row.get("options")
    letter = str(row.get("answer_letter") or "").strip().upper()
    if not question or not uuid or not isinstance(options, list) or not 2 <= len(options) <= len(LETTERS):
        return None
    options = [str(o).strip() for o in options]
    if not all(options) or len(set(options)) != len(options) or len(letter) != 1 or letter not in LETTERS[: len(options)]:
        return None
    category = str(row.get("field") or "").strip() or None
    return BenchmarkItem(
        id=f"supergpqa-{uuid}",
        prompt=format_prompt(question, options, category),
        data={
            "question": question,
            "options": options,
            "answer": letter,
            "n_options": len(options),
            "category": category,
            "difficulty": str(row.get("difficulty") or ""),
        },  # fmt: skip
    )


def check_file(path: str | None = None, sha256: str = cst.SUPERGPQA_SHA256) -> str:
    """The path of the pinned local SuperGPQA file (path, else env cst.SUPERGPQA_PATH_ENV); SuperGpqaUnavailableError
    when no path is set, the file is missing or its sha256 is not the pinned one. The pool draw runs it as a preflight
    (driver.check_term_sources)."""
    path = path or os.getenv(cst.SUPERGPQA_PATH_ENV, "").strip()
    if not path:
        raise SuperGpqaUnavailableError(
            f"SuperGPQA is not configured: set {cst.SUPERGPQA_PATH_ENV} to a local copy of {cst.SUPERGPQA_DATASET} "
            f"{cst.SUPERGPQA_FILE} @{cst.SUPERGPQA_REVISION}"
        )
    if not os.path.isfile(path):
        raise SuperGpqaUnavailableError(f"SuperGPQA file {path} ({cst.SUPERGPQA_PATH_ENV}) does not exist")
    found = _sha256(path)
    if found != sha256:
        raise SuperGpqaUnavailableError(
            f"SuperGPQA file {path} has sha256 {found}, not the pinned {sha256} ({cst.SUPERGPQA_REVISION})"
        )
    return path


def load_items(path: str | None = None, sha256: str = cst.SUPERGPQA_SHA256) -> list[BenchmarkItem]:
    """Every item of the pinned local SuperGPQA file (check_file). Raises SuperGpqaUnavailableError when no path is set,
    the file is missing, its sha256 is not the pinned one or it repeats a uuid. Rows item_from_row refuses are left out."""
    path = check_file(path, sha256)
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = item_from_row(json.loads(line))
                if item is not None:
                    items.append(item)
    if len({item.id for item in items}) != len(items):
        raise SuperGpqaUnavailableError(f"SuperGPQA file {path} repeats a uuid")
    return items


def draw_items(items: list[BenchmarkItem], avoid_questions: set[str] = frozenset()) -> list[BenchmarkItem]:
    """The items the MCQ draw may take: difficulty in cst.SUPERGPQA_DIFFICULTIES, a question text (question_key) that no
    other SuperGPQA item repeats and that is not in avoid_questions (the MMLU-Pro pool's question keys)."""
    counts: dict[str, int] = {}
    for item in items:
        key = question_key(item.data["question"])
        counts[key] = counts.get(key, 0) + 1
    return [
        item
        for item in items
        if item.data.get("difficulty") in cst.SUPERGPQA_DIFFICULTIES
        and counts[question_key(item.data["question"])] == 1
        and question_key(item.data["question"]) not in avoid_questions
    ]
