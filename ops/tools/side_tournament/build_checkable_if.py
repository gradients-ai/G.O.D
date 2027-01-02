"""Rebuild the IF pool's maths-prompt rows as checkable IF questions (round 1 of the Cascade tournament): a maths base
prompt with 1 or 2 format rules and a number answer, graded by validator/tasks/rewards/answer_rules.py (answer right and
every rule held 1, answer right only CHECKABLE_IF_ANSWER_ONLY, otherwise 0).

Candidates: IF pool rows of source if_multi whose source_id (the `key` of allenai/IF_multi_constraints_upto5) starts with
one of CHECKABLE_PREFIXES. That key is the id of the Tulu-3 SFT mixture row the IF-RLVR prompt was made from
(allenai/tulu-3-sft-mixture, columns id, messages, source; read at a pinned revision, only the rows of the two subsets):

  1. Join on the id, then confirm on the text: build_if_dataset.base_id(the source's user turn) must equal the row's
     base_id (the IF-RLVR prompt is the source problem plus constraint sentences, which the IF build cut out again). An id
     that resolves to another text is not checkable. An id that does not resolve is joined on base_id alone: exactly one
     source row with that base_id, else not checkable (unresolved or ambiguous).
  2. Gold = the last balanced \\boxed{...} of the source's assistant turn (math_answer.py's rule). It must be one number:
     an integer, a decimal of at most 4 places, a/b or \\frac{a}{b} (a sign, "$" and thousands commas allowed); it is
     stored normalised (e.g. "1200", "-0.75", "3/4"). Anything else (an expression, an interval, several values, a unit)
     is not checkable.
  3. Second reference, the GSM8K-style subset only: the expected_answer of nvidia/OpenMathInstruct-2, as the Tulu subset
     ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k carries it (its problem, expected_answer columns; the subset is the
     OpenMathInstruct-2 rows the mixture took, so OpenMathInstruct-2 itself, 14M rows, is not streamed), by the problem's
     base_id. Both present and not equal as numbers: not checkable. No reference found: counted, still checkable.

A checkable row is built again from its base prompt (same base_id, source and source_id, new id): rules from
answer_item_rules.draw_rules(base prompt, None, Random(f"{PUBLIC_SEED}:checkable:{base_id}"), NUMBER, gold) (a primary
rule, on half the rows a second; the gold's form only gates own:precision, own:as_fraction and own:answer_in_words);
prompt = base prompt, a blank line, then the draw's sentences (how to state the answer first); extra {id, base_id,
answer_item_rules.row_extra (instruction_ids, kwargs, content, answer_kind "number", answer_only, stem = the base
prompt, tail), answer, checkable true}, validated with answer_rules.validate_answer_rows. The base
prompt text is the IF build's base_prompts.jsonl entry (--base-prompts, keyed by base_id: the exact text the IF build
paired), else the source's user turn (same base_id, so the same normalised words; counted). Every other row, the
candidates that are not checkable included, is copied byte for byte.

Overlap with the maths pool (round 2's test): every candidate row (checkable or not: both are maths problems) whose base
prompt equals a maths pool question (base_id: the normalised words) or shares a run of OVERLAP_WORDS words with one
(a prompt under OVERLAP_WORDS words: equality only) is dropped from the output file altogether, so neither problem sits
in the other stage's training file. overlap_index / overlapping are the same check for the draw-time guard.

    python -m ops.tools.side_tournament.build_checkable_if --pool /data/if/2027-01-02/pool.jsonl \\
        --base-prompts /data/if/2027-01-01/base_prompts.jsonl --tulu /data/tulu3/ --gsm8k-ref /data/gsm8k50k/train.parquet \\
        --maths-pool /data/maths/2027-01-02/pool.jsonl --maths-manifest /data/maths/2027-01-02/manifest.json \\
        --out /data/if/2027-01-03 --version 2027-01-03

--tulu is a directory of the mixture's parquet files (or a jsonl file of {id, messages, source} rows); --tulu-revision
and --gsm8k-ref-revision record the pinned revisions in the manifest. --maths-pool may be given more than once (a maths
set of train.jsonl + test.jsonl). Writes only under --out: pool.jsonl and manifest.json (json.dumps(indent=2) plus a
newline; the tool prints its sha256, the value to pin in stages.py after a hand check of 100 golds per source and the
upload). Files are read line by line and parquet batch by batch. Stdlib plus pyarrow for the parquet sources.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from fractions import Fraction
from pathlib import Path

from ops.tools.side_tournament import answer_item_rules as air
from ops.tools.side_tournament.build_code_dataset import ngram_hashes
from ops.tools.side_tournament.build_code_dataset import words
from ops.tools.side_tournament.build_if_dataset import PUBLIC_SEED
from ops.tools.side_tournament.build_if_dataset import base_id
from validator.tasks.rewards.answer_rules import validate_answer_rows


SCHEMA_VERSION = 1
POOL_FILE = "pool.jsonl"
MANIFEST_FILE = "manifest.json"
TULU_DATASET = "allenai/tulu-3-sft-mixture"
GSM8K_REF_DATASET = "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k"  # nvidia/OpenMathInstruct-2's expected_answer
NUMINA = "numinamath_tir"
GSM8K = "gsm8k"
# source_id prefix -> the short source name in the counts
CHECKABLE_PREFIXES = {
    "ai2-adapt-dev/numinamath_tir_math_decontaminated_": NUMINA,
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k_": GSM8K,
}
OVERLAP_WORDS = 14  # a shared run of 14 words (the contamination index's rule: two chained 13-grams)
MAX_DECIMALS = 4
READ_BYTES = 1 << 20
NOT_CHECKABLE_REASONS = (
    "unresolved",
    "ambiguous",
    "text_mismatch",
    "no_base_prompt",
    "no_box",
    "not_a_number",
    "reference_disagrees",
    "duplicate_base",
)


class CheckableBuildError(ValueError):
    pass


# ---- gold answers


def last_boxed(text: str) -> str | None:
    """The content of the last balanced \\boxed{...} (math_answer.py's rule), None without one."""
    opening = "\\boxed{"
    start = text.rfind(opening)
    while start != -1:
        depth, index = 1, start + len(opening)
        while index < len(text):
            char = text[index]
            if char == "\\" and index + 1 < len(text):
                index += 2
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start + len(opening) : index]
            index += 1
        start = text.rfind(opening, 0, start)
    return None


_INT = r"\d{1,3}(?:,\d{3})+|\d+"
_FRAC = re.compile(r"(-?)\\d?frac\{(\d+)\}\{(\d+)\}")
_SLASH = re.compile(r"(-?)(\d+)/(\d+)")
_DECIMAL = re.compile(rf"(-?)({_INT})(?:\.(\d+))?")


def parse_gold(value: str) -> str | None:
    """The gold as one normalised number ("1200", "-0.75", "3/4"), None when it is not one number."""
    text = value.strip()
    text = re.sub(r"^\$+|\$+$", "", text).strip()
    text = text.replace("\\$", "").replace("\\!", "").replace("\\,", "").replace(" ", "").replace("−", "-")
    text = text.removeprefix("+")
    found = _FRAC.fullmatch(text)
    if found:
        top, bottom = int(found.group(2)), int(found.group(3))
        return None if bottom == 0 else f"{found.group(1)}{top}/{bottom}"
    found = _SLASH.fullmatch(text)
    if found:
        return None if int(found.group(3)) == 0 else f"{found.group(1)}{int(found.group(2))}/{int(found.group(3))}"
    found = _DECIMAL.fullmatch(text)
    if not found:
        return None
    sign, whole, places = found.group(1), found.group(2).replace(",", ""), found.group(3)
    if places is not None and len(places) > MAX_DECIMALS:
        return None
    number = str(int(whole)) + (f".{places}" if places else "")
    return ("-" if sign and Fraction(number) != 0 else "") + number


def same_number(a: str, b: str) -> bool:
    try:
        return Fraction(a) == Fraction(b)
    except (ValueError, ZeroDivisionError):
        return False


# ---- overlap with the maths pool


@dataclass
class OverlapIndex:
    """The maths pool's questions as base_ids and OVERLAP_WORDS-word n-gram hashes."""

    base_ids: set
    ngrams: set
    questions: int = 0


def overlap_index(texts: Iterable[str]) -> OverlapIndex:
    index = OverlapIndex(set(), set())
    for text in texts:
        index.questions += 1
        index.base_ids.add(base_id(text))
        index.ngrams |= ngram_hashes(text, OVERLAP_WORDS)
    return index


def overlapping(text: str, index: OverlapIndex) -> str | None:
    """ "equal" when the text's normalised words equal a maths question's, "shared_run" when it shares a run of
    OVERLAP_WORDS words with one (checked only from OVERLAP_WORDS words on), else None."""
    if base_id(text) in index.base_ids:
        return "equal"
    if len(words(text)) >= OVERLAP_WORDS and not ngram_hashes(text, OVERLAP_WORDS).isdisjoint(index.ngrams):
        return "shared_run"
    return None


def maths_texts(paths: Iterable[str]) -> Iterator[str]:
    """The question text (prompt) of every row of maths pool files, line by line."""
    for path in paths:
        with open(path, "rb") as f:
            for number, raw in enumerate(f, start=1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if not isinstance(row, dict) or not isinstance(row.get("prompt"), str):
                    raise CheckableBuildError(f"{path} line {number}: no prompt")
                yield row["prompt"]


# ---- sources


def _iter_parquet(path: str, columns: list[str], batch: int = 512) -> Iterator[dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = [c for c in columns if c in pf.schema_arrow.names]
    for part in pf.iter_batches(batch_size=batch, columns=names):
        yield from part.to_pylist()


def _iter_rows(path: str, columns: list[str]) -> Iterator[dict]:
    """Rows of a parquet file, a directory of them (sorted) or a jsonl file."""
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith(".parquet"):
                yield from _iter_parquet(os.path.join(path, name), columns)
        return
    if path.endswith(".parquet"):
        yield from _iter_parquet(path, columns)
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _turn(messages: object, role: str, last: bool = False) -> str | None:
    if not isinstance(messages, list):
        return None
    found = [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == role]
    found = [t for t in found if isinstance(t, str)]
    if not found:
        return None
    return found[-1] if last else found[0]


def source_of(source_id: str) -> str | None:
    for prefix, name in CHECKABLE_PREFIXES.items():
        if source_id.startswith(prefix):
            return name
    return None


@dataclass
class SourceRow:
    user: str
    gold_raw: str | None
    base: str


def read_tulu(path: str, wanted_ids: set[str], wanted_bases: set[str]) -> tuple[dict[str, SourceRow], dict[str, list[str]]]:
    """(id -> source row, for the wanted ids; base_id -> ids of every subset row whose base_id is wanted)."""
    by_id: dict[str, SourceRow] = {}
    by_base: dict[str, list[str]] = {}
    for row in _iter_rows(path, ["id", "messages", "source"]):
        rid = str(row.get("id") or "")
        if source_of(rid) is None:
            continue
        user = _turn(row.get("messages"), "user")
        if user is None:
            continue
        bid = base_id(user)
        if bid in wanted_bases:
            by_base.setdefault(bid, []).append(rid)
        if rid in wanted_ids or bid in wanted_bases:
            assistant = _turn(row.get("messages"), "assistant", last=True) or ""
            by_id[rid] = SourceRow(user=user, gold_raw=last_boxed(assistant), base=bid)
    return by_id, by_base


def read_reference(path: str, wanted_bases: set[str]) -> dict[str, list[str]]:
    """base_id of the problem -> its expected_answer values (OpenMathInstruct-2's, via the Tulu GSM8K subset)."""
    out: dict[str, list[str]] = {}
    for row in _iter_rows(path, ["problem", "expected_answer"]):
        problem = row.get("problem")
        if not isinstance(problem, str):
            continue
        bid = base_id(problem)
        if bid in wanted_bases:
            out.setdefault(bid, []).append(str(row.get("expected_answer") or ""))
    return out


# ---- rows


def checkable_row(base: dict, gold: str) -> dict:
    """The rebuilt row of a checkable base prompt ({base_id, source, source_id, prompt}) with its gold (normalised)."""
    prompt_text = base["prompt"]
    draw = air.draw_rules(prompt_text, None, random.Random(f"{PUBLIC_SEED}:checkable:{base['base_id']}"), air.NUMBER, gold)
    ids, kwargs_list = draw.ids, draw.kwargs
    prompt = prompt_text + "\n\n" + " ".join(draw.sentences)
    spec = json.dumps(
        {"base_id": base["base_id"], "ids": ids, "kwargs": kwargs_list, "prompt": prompt, "checkable": True}, sort_keys=True
    )
    qid = "if-" + hashlib.blake2b(spec.encode(), digest_size=8).hexdigest()
    extra = {
        "id": qid,
        "base_id": base["base_id"],
        **air.row_extra(air.NUMBER, prompt_text, None, draw, air.CHECKABLE_IF_ANSWER_ONLY),
        "answer": gold,
        "checkable": True,
    }
    return {
        "id": qid,
        "prompt": prompt,
        "base_id": base["base_id"],
        "source": base["source"],
        "source_id": base["source_id"],
        "instruction_ids": ids,
        "kwargs": kwargs_list,
        "extra": json.dumps(extra),
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(READ_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _pool_rows(path: str) -> Iterator[tuple[bytes, dict]]:
    with open(path, "rb") as f:
        for number, raw in enumerate(f, start=1):
            line = raw.rstrip(b"\r\n")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise CheckableBuildError(f"{path} line {number}: not JSON ({e})") from e
            if not isinstance(row, dict):
                raise CheckableBuildError(f"{path} line {number}: not a JSON object")
            yield line, row


def _candidate(row: dict) -> str | None:
    return source_of(str(row.get("source_id") or "")) if row.get("source") == "if_multi" else None


def read_base_prompts(path: str | None, wanted: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path:
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("base_id") in wanted:
                out[row["base_id"]] = row["prompt"]
    return out


def build(
    pool_path: str,
    out: str,
    tulu_path: str,
    maths_paths: list[str],
    base_prompts_path: str | None = None,
    reference_path: str | None = None,
    version: str | None = None,
    source_info: dict | None = None,
    maths_manifest_sha256: str | None = None,
    built_at: str | None = None,
) -> tuple[dict, str]:
    """Write out/pool.jsonl and out/manifest.json; (manifest, manifest sha256)."""
    # pass 1: the candidates
    rows_read = 0
    candidates: dict[str, int] = Counter()
    cand_ids: set[str] = set()
    cand_bases: set[str] = set()
    for _, row in _pool_rows(pool_path):
        rows_read += 1
        name = _candidate(row)
        if name is not None:
            candidates[name] += 1
            cand_ids.add(str(row["source_id"]))
            cand_bases.add(str(row["base_id"]))
    base_text = read_base_prompts(base_prompts_path, cand_bases)
    by_id, by_base = read_tulu(tulu_path, cand_ids, cand_bases)
    reference = read_reference(reference_path, cand_bases) if reference_path else None
    index = overlap_index(maths_texts(maths_paths))

    stats = {name: Counter() for name in CHECKABLE_PREFIXES.values()}
    examples: dict[str, list] = {}
    seen_bases: set[str] = set()
    written = checkable_written = 0
    overlap = Counter()
    primary_rules, second_rules, tails = Counter(), Counter(), 0
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest, size = hashlib.sha256(), 0
    written_extras: list[str] = []
    with open(out_dir / POOL_FILE, "wb") as sink:
        for line, row in _pool_rows(pool_path):
            name = _candidate(row)
            data = line
            if name is not None:
                s = stats[name]
                sid, bid = str(row["source_id"]), str(row["base_id"])
                reason, gold, base = _judge(sid, bid, name, by_id, by_base, reference, base_text, seen_bases, s)
                text = base["prompt"] if base else base_text.get(bid) or (by_id[sid].user if sid in by_id else None)
                hit = overlapping(text, index) if text else None
                if hit is not None:
                    overlap[f"{'checkable' if reason is None else 'plain'}_{hit}"] += 1
                    s["overlap_dropped"] += 1
                    seen_bases.add(bid)
                    continue
                if reason is None:
                    s["checkable"] += 1
                    seen_bases.add(bid)
                    new = checkable_row(base, gold)
                    primary_rules[new["instruction_ids"][0]] += 1
                    if len(new["instruction_ids"]) > 1:
                        second_rules[new["instruction_ids"][1]] += 1
                    tails += bool(json.loads(new["extra"])["tail"])
                    written_extras.append(new["extra"])
                    data = json.dumps(new).encode()
                    checkable_written += 1
                    if len(examples.setdefault(name, [])) < 3:
                        examples[name].append({"source_id": sid, "gold": gold})
                else:
                    s[reason] += 1
            data += b"\n"
            sink.write(data)
            digest.update(data)
            size += len(data)
            written += 1
    validate_answer_rows(written_extras)

    in_sha = _sha256(pool_path)
    if (out_dir / POOL_FILE).stat().st_size != size:
        raise CheckableBuildError("pool.jsonl size does not match the bytes written")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "stage": "if",
        "version": version,
        "built_at": built_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": (
            "The IF pool with its maths-prompt rows rebuilt as checkable IF questions (answer_rules reward) where the "
            "source's reference answer is one number; every other row copied byte for byte; rows overlapping the maths "
            "pool dropped. ops/tools/side_tournament/build_checkable_if.py."
        ),
        "sources": source_info or {},
        "config": {
            "public_seed": PUBLIC_SEED,
            "overlap_words": OVERLAP_WORDS,
            "max_decimals": MAX_DECIMALS,
            "answer_only": air.CHECKABLE_IF_ANSWER_ONLY,
            "content": air.ANSWER_ROW_CONTENT,
            "second_reference": (
                f"{GSM8K} only: expected_answer of nvidia/OpenMathInstruct-2 as {GSM8K_REF_DATASET} carries it"
                if reference_path
                else "not applied (no --gsm8k-ref)"
            ),
        },
        "counts": {
            "rows_read": rows_read,
            "candidates": dict(candidates),
            "per_source": {
                name: {
                    r: s.get(r, 0)
                    for r in (
                        "joined_by_id",
                        "joined_by_base_id",
                        "second_reference_agrees",
                        "no_second_reference",
                        "base_prompt_from_source",
                        "overlap_dropped",
                        "checkable",
                        *NOT_CHECKABLE_REASONS,
                    )
                }
                for name, s in stats.items()
            },
            "overlap_dropped": sum(overlap.values()),
            "overlap": dict(sorted(overlap.items())),
            "rows_written": written,
            "checkable_rows_written": checkable_written,
        },
        "rules": {
            "primary": dict(primary_rules.most_common()),
            "second": dict(second_rules.most_common()),
            "tail_primary": tails,
            "with_second": sum(second_rules.values()),
        },
        "maths_pool": {
            "manifest_sha256": maths_manifest_sha256,
            "files": [os.path.basename(p) for p in maths_paths],
            "questions": index.questions,
        },
        "gold_hand_check": "to do before the pool is pinned: 100 golds per source checked by hand, wrong ones counted here",
        "examples": examples,
        "merged_from": {"pool_sha256": in_sha, "path": os.path.basename(pool_path)},
        "files": {POOL_FILE: {"sha256": digest.hexdigest(), "bytes": size, "rows": written}},
    }
    raw = (json.dumps(manifest, indent=2) + "\n").encode()
    (out_dir / MANIFEST_FILE).write_bytes(raw)
    return manifest, hashlib.sha256(raw).hexdigest()


def _judge(sid, bid, name, by_id, by_base, reference, base_text, seen_bases, s) -> tuple[str | None, str | None, dict | None]:
    """(reason it is not checkable or None, normalised gold, base prompt dict) of one candidate row; counts the join."""
    if bid in seen_bases:
        return "duplicate_base", None, None
    source = by_id.get(sid)
    if source is not None:
        if source.base != bid:
            return "text_mismatch", None, None
        s["joined_by_id"] += 1
    else:
        matches = by_base.get(bid, [])
        if not matches:
            return "unresolved", None, None
        if len(matches) > 1:
            return "ambiguous", None, None
        source = by_id[matches[0]]
        s["joined_by_base_id"] += 1
    if source.gold_raw is None:
        return "no_box", None, None
    gold = parse_gold(source.gold_raw)
    if gold is None:
        return "not_a_number", None, None
    if name == GSM8K and reference is not None:
        refs = reference.get(bid)
        if refs:
            parsed = [parse_gold(r) for r in refs]
            if any(p is None or not same_number(p, gold) for p in parsed):
                return "reference_disagrees", None, None
            s["second_reference_agrees"] += 1
        else:
            s["no_second_reference"] += 1
    text = base_text.get(bid)
    if text is None:
        text = source.user.strip()
        s["base_prompt_from_source"] += 1
        if base_id(text) != bid:
            return "no_base_prompt", None, None
    return None, gold, {"base_id": bid, "source": "if_multi", "source_id": sid, "prompt": text}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True, help="the IF pool.jsonl")
    parser.add_argument("--base-prompts", help="the IF build's base_prompts.jsonl (the paired base prompt texts)")
    parser.add_argument("--tulu", required=True, help="allenai/tulu-3-sft-mixture: a directory of its parquet files or a jsonl")
    parser.add_argument("--tulu-revision", help="the mixture's pinned revision (recorded)")
    parser.add_argument("--gsm8k-ref", help=f"{GSM8K_REF_DATASET}'s parquet (second reference of the GSM8K-style rows)")
    parser.add_argument("--gsm8k-ref-revision", help="its pinned revision (recorded)")
    parser.add_argument("--maths-pool", action="append", required=True, help="a maths pool file (jsonl with prompt); repeatable")
    parser.add_argument("--maths-manifest", help="the maths pool's manifest.json (its sha256 is recorded)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args(argv)
    info = {
        "if_pool": {"path": args.pool},
        "tulu": {"dataset": TULU_DATASET, "revision": args.tulu_revision, "subsets": sorted(CHECKABLE_PREFIXES)},
        "base_prompts": {"path": args.base_prompts, "sha256": _sha256(args.base_prompts) if args.base_prompts else None},
    }
    if args.gsm8k_ref:
        info["second_reference"] = {"dataset": GSM8K_REF_DATASET, "revision": args.gsm8k_ref_revision}
    maths_sha = _sha256(args.maths_manifest) if args.maths_manifest else None
    manifest, sha = build(
        args.pool, args.out, args.tulu, args.maths_pool, args.base_prompts, args.gsm8k_ref, args.version, info, maths_sha
    )
    print(json.dumps({"counts": manifest["counts"], "files": manifest["files"], "manifest_sha256": sha}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
