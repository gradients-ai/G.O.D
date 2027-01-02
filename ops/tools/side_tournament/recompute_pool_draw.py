"""Recompute a completed Cascade tournament's stage pools from their published seeds and check them. Anyone can run it.

The seeds are published once the tournament is completed (GET /cascade/pool-seeds?tournament_id=..., see
docs/miner_cascade.md). Each stage's pool is pool.draw_stage_pool(candidates, seed, stage, exclude): candidates are every
question of the stage's frozen question set (source_ref: its one questions file; IF and maths pool.jsonl, code
questions.jsonl), exclude
the ids the draw left out (the code audit's exclusions and the benchmark overlaps, driver.pool_source_of_rows; for IF also
the checkable questions that overlap the maths set, driver.maths_overlap_ids, so the maths set is downloaded too).

    python -m ops.tools.side_tournament.recompute_pool_draw seeds.json [--api-url URL | --base-url URL] [--pool pool.json]
        [--mcq-term] [--mmlu-pro-term] [--stage-rules]

seeds.json is the endpoint's response. Each stage's file set (stages.stage_dataset: its manifest, questions file and, for
code, its pool audit) is downloaded into a temporary directory from the public subnet API (--api-url, default
PUBLIC_API_URL: GET /cascade/stage-files?tournament_id=&stage=&file=, served once the tournament is completed), or with
--base-url from a bucket that serves the stage keys publicly. The manifest must have the sha256 pinned in stages.py, and
every file the sha256 its manifest gives. No key or credential is needed. Checks, per stage: the source_ref, the sha256
of the candidate ids and of the excluded ids match the published ones, and the split sizes match; prints the sha256 of
each split's sorted ids. With --pool (a JSON list of {"stage", "split", "question_id"} rows, e.g. an export of side_pool)
the recomputed splits are also compared with it. With --mcq-term it also draws round 1's MCQ term from the IF seed
(mcq_term_draw; needs the validator's dependencies, MMLU-Pro from the hub and the pinned file of the harder source,
bcst.MCQ_TERM_HARD_SOURCE: SuperGPQA, env SIDE_SUPERGPQA_PATH, or GPQA, env SIDE_GPQA_PATH) and prints its ids, set hash
and records hash (the rules and GPQA's option order); --mmlu-pro-term draws the MMLU-Pro-only term (mmlu_pro_term_draw).
With --stage-rules it also draws the format rules of the maths and code splits (validator/side_tournament/stage_rules.py:
maths r2 and gate_final, code final) from each stage's seed and questions file and prints each split's ruled ids and
records_hash, the values the round record stores. Exit 1 on any mismatch. Writes nothing but its temporary files.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Callable
from collections.abc import Collection
from urllib.parse import urlencode

import httpx

from validator.side_tournament import pool
from validator.side_tournament import stages


DOWNLOAD_TIMEOUT_S = 600.0


class DrawMismatch(ValueError):
    """The recomputed draw does not match what was published or stored."""


def recompute_stage_draw(entry: dict, candidates: list[pool.Candidate], exclude: Collection[str]) -> dict[str, list[str]]:
    """The stage pool of a published seeds entry ({stage, seed, candidates_sha256, pool_excluded_sha256, split_sizes, ...})
    drawn again from the stage's candidates and excluded ids. DrawMismatch when the candidate ids, the excluded ids or the
    split sizes are not the published ones."""
    stage = stages.as_stage(entry["stage"])
    published = entry.get("candidates_sha256")
    if published is not None and pool.candidate_ids_sha256(candidates) != published:
        raise DrawMismatch(f"{stage.value}: the candidate ids hash to {pool.candidate_ids_sha256(candidates)}, not {published}")
    published = entry.get("pool_excluded_sha256")
    if published is not None and pool.excluded_ids_sha256(exclude) != published:
        raise DrawMismatch(f"{stage.value}: the excluded ids hash to {pool.excluded_ids_sha256(exclude)}, not {published}")
    splits = pool.draw_stage_pool(candidates, entry["seed"], stage, exclude=exclude)
    sizes = {split: len(ids) for split, ids in splits.items() if ids}
    if entry.get("split_sizes") and sizes != entry["split_sizes"]:
        raise DrawMismatch(f"{stage.value}: split sizes {sizes}, published {entry['split_sizes']}")
    return splits


def compare_with_pool(stage: str, splits: dict[str, list[str]], rows: list[dict]) -> None:
    """DrawMismatch unless the stored pool rows of the stage are exactly the recomputed splits."""
    stored: dict[str, set[str]] = {}
    for row in rows:
        if row["stage"] == stage:
            stored.setdefault(row["split"], set()).add(str(row["question_id"]))
    drawn = {split: set(ids) for split, ids in splits.items() if ids}
    if stored != drawn:
        raise DrawMismatch(f"{stage}: the recomputed pool differs from the stored one")


def split_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


# The public subnet API (subnet_api/settings.py): it serves a completed tournament's stage files.
PUBLIC_API_URL = "https://api.sn56.io"

# (stage dataset, kind: manifest | train | test | pool_audit) -> the url of that file.
FileUrls = Callable[[stages.StageDataset, str], str]


def public_url(base_url: str, key: str) -> str:
    return f"{base_url.rstrip('/')}/{key}"


def api_file_urls(api_url: str, tournament_id: str) -> FileUrls:
    """The stage files from the public API's GET /cascade/stage-files (404 until the tournament is completed)."""

    def url(dataset: stages.StageDataset, kind: str) -> str:
        query = urlencode({"tournament_id": tournament_id, "stage": dataset.stage.value, "file": kind})
        return f"{api_url.rstrip('/')}/cascade/stage-files?{query}"

    return url


def bucket_file_urls(base_url: str) -> FileUrls:
    """The stage files at their bucket keys under base_url (a bucket that serves them publicly)."""

    def url(dataset: stages.StageDataset, kind: str) -> str:
        names = {
            "manifest": stages.DATASET_MANIFEST_NAME,
            "questions": dataset.questions_file,
            "pool_audit": dataset.pool_audit_file,
        }
        return public_url(base_url, dataset.prefix + names[kind])

    return url


def download(url: str, path: str) -> str:
    """Stream url to path; its sha256. Any HTTP error raises."""
    digest = hashlib.sha256()
    with httpx.stream("GET", url, timeout=DOWNLOAD_TIMEOUT_S, follow_redirects=True) as response:
        response.raise_for_status()
        with open(path, "wb") as f:
            for block in response.iter_bytes(1 << 20):
                digest.update(block)
                f.write(block)
    return digest.hexdigest()


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _checked_download(url: str, path: str, expected_sha256: str, what: str) -> None:
    actual = download(url, path)
    if actual != expected_sha256:
        raise DrawMismatch(f"{what}: {url} has sha256 {actual}, pinned {expected_sha256}")


def _rows(path: str):
    from validator.side_tournament.public_questions import _json_lines

    for row in _json_lines(path):
        if isinstance(row, dict):
            yield row.get("prompt"), row.get("extra")


def public_stage_source(stage: stages.Stage | str, urls: FileUrls, scratch: str):
    """The stage's PoolSource (driver.pool_source_of_rows) from its pinned file set at the public urls (api_file_urls or
    bucket_file_urls), every file checked against its pinned sha256 (a wrong file is a DrawMismatch). Files go to
    scratch."""
    from validator.side_tournament import stage_data
    from validator.side_tournament.driver import pool_source_of_rows
    from validator.tasks.datasets.fetch import DataFetchError

    dataset = stages.stage_dataset(stage)
    name = dataset.stage.value
    os.makedirs(os.path.join(scratch, name), exist_ok=True)

    def local(file_name: str) -> str:
        return os.path.join(scratch, name, file_name)

    try:
        download(urls(dataset, "manifest"), local(stages.DATASET_MANIFEST_NAME))
        manifest = stage_data.checked_manifest(dataset, _read(local(stages.DATASET_MANIFEST_NAME)))
        questions_sha256 = stage_data.manifest_file_sha256(manifest, dataset, dataset.questions_file)
        audit_excluded: frozenset[str] = frozenset()
        if dataset.pool_audit_key is not None:
            download(urls(dataset, "pool_audit"), local(dataset.pool_audit_file))
            audit_excluded = stage_data.checked_audit_exclusions(dataset, _read(local(dataset.pool_audit_file)), questions_sha256)
    except DataFetchError as e:
        raise DrawMismatch(str(e)) from e
    _checked_download(urls(dataset, "questions"), local(dataset.questions_file), questions_sha256, name)
    return pool_source_of_rows(dataset.stage, _rows(local(dataset.questions_file)), dataset.source_ref, audit_excluded)


def check_stage(entry: dict, source, rows: list[dict] | None) -> dict[str, list[str]]:
    """The stage's recomputed splits from its PoolSource, checked against the published entry (and the stored rows)."""
    stage = stages.as_stage(entry["stage"])
    if source.source_ref != entry.get("source_ref"):
        raise DrawMismatch(f"{stage.value}: the question set is {source.source_ref}, the draw used {entry.get('source_ref')}")
    splits = recompute_stage_draw(entry, source.candidates, source.pool_excluded)
    if rows is not None:
        compare_with_pool(stage.value, splits, rows)
    return splits


def mmlu_pro_term_draw(seeds: dict, build=None) -> dict:
    """Round 1's MMLU-Pro term items, drawn again from the published IF pool seed (gates.build_mmlu_pro_term_set: the
    MMLU-Pro test split at its pinned revision, without the crown's fixed 500): the draw seed, the sorted ids, the hash of
    the drawn ids and of the crown set it leaves out. build (tests): replaces gates.build_mmlu_pro_term_set."""
    if build is None:
        from validator.side_tournament import gates

        build = gates.build_mmlu_pro_term_set
    entry = next((e for e in seeds["stages"] if stages.as_stage(e["stage"]).value == "if"), None)
    if entry is None:
        raise DrawMismatch("the seeds have no IF stage: the MMLU-Pro term is drawn from its seed")
    drawn = build(entry["seed"])
    return {
        "seed": drawn.seed,
        "question_ids": sorted(drawn.question_ids),
        "set_hash": drawn.set_hash,
        "excluded_set_hash": drawn.excluded_set_hash,
    }


def mcq_term_draw(seeds: dict, build=None) -> dict:
    """Round 1's MCQ term, drawn again from the published IF pool seed (gates.build_mcq_term_set): the draw seed, the ids
    in question order with their cells, the set hash, the records hash and the crown set's hash it leaves out. build
    (tests): replaces gates.build_mcq_term_set."""
    if build is None:
        from validator.side_tournament import gates

        build = gates.build_mcq_term_set
    entry = next((e for e in seeds["stages"] if stages.as_stage(e["stage"]).value == "if"), None)
    if entry is None:
        raise DrawMismatch("the seeds have no IF stage: the MCQ term is drawn from its seed")
    drawn = build(entry["seed"])
    return {
        "seed": drawn.seed,
        "question_ids": list(drawn.question_ids),
        "cells": dict(drawn.cells or {}),
        "set_hash": drawn.set_hash,
        "records_hash": drawn.records_hash,
        "excluded_set_hash": drawn.excluded_set_hash,
    }


def with_maths_overlap(source, maths_source):
    """The IF source with the checkable questions that overlap the maths set excluded, as the validator's draw does
    (driver._guard_maths_overlap, driver.maths_overlap_ids)."""
    from validator.side_tournament.driver import maths_overlap_ids

    overlap = maths_overlap_ids(source.candidates, [c.prompt for c in maths_source.candidates])
    return dataclasses.replace(source, pool_excluded=source.pool_excluded | frozenset(overlap)) if overlap else source


def stage_rules_draw(stage: stages.Stage | str, seed: str, splits: dict[str, list[str]], questions) -> dict[str, dict]:
    """The format rules of the stage's ruled splits (stage_rules.ruled_splits), drawn again from the stage's seed:
    {split: {"ruled_ids" (sorted), "tail_ids" (sorted), "records_hash"}}. questions: the stage's questions file as
    (prompt, extra) rows (the first row of an id counts, as the validator cuts them). {} for a stage without rules."""
    from validator.side_tournament import stage_rules
    from validator.side_tournament.round_test_set import question_id

    stage = stages.as_stage(stage)
    wanted = {split: ids for split, ids in splits.items() if ids and split in stage_rules.ruled_splits(stage)}
    if not wanted:
        return {}
    key = stages.question_id_key(stage)
    needed = {qid for ids in wanted.values() for qid in ids}
    by_id: dict[str, tuple] = {}
    for prompt, extra in questions:
        qid = question_id(extra, key)
        if qid in needed and qid not in by_id:
            by_id[qid] = (prompt, extra)
    missing = needed - set(by_id)
    if missing:
        raise DrawMismatch(f"{stage.value}: {len(missing)} drawn questions are not in the questions file")
    out = {}
    for split, ids in wanted.items():
        _, drawn = stage_rules.rule_rows(stage, str(seed), split, [(qid, *by_id[qid]) for qid in sorted(ids)])
        out[split] = {
            "ruled_ids": sorted(drawn.ruled_ids),
            "tail_ids": sorted(drawn.tail_ids),
            "records_hash": drawn.records_hash,
        }
    return out


def run(seeds: dict, urls: FileUrls, rows: list[dict] | None, scratch: str, stage_rules: bool = False) -> int:
    failed = False
    for entry in seeds["stages"]:
        stage = stages.as_stage(entry["stage"])
        try:
            source = public_stage_source(stage, urls, scratch)
            if stage == stages.Stage.IF:
                source = with_maths_overlap(source, public_stage_source(stages.Stage.MATHS, urls, scratch))
            splits = check_stage(entry, source, rows)
        except (DrawMismatch, httpx.HTTPError) as e:
            print(f"MISMATCH {stage.value}: {e}" if isinstance(e, httpx.HTTPError) else f"MISMATCH {e}")
            failed = True
            continue
        for split, ids in splits.items():
            if ids:
                print(f"{stage.value} {split}: {len(ids)} questions, sha256 {split_sha256(ids)}")
        if stage_rules:
            dataset = stages.stage_dataset(stage)
            questions = _rows(os.path.join(scratch, stage.value, dataset.questions_file))
            try:
                drawn = stage_rules_draw(stage, entry["seed"], splits, questions)
            except DrawMismatch as e:
                print(f"MISMATCH {e}")
                failed = True
                continue
            for split, rules in drawn.items():
                print(
                    f"{stage.value} {split} rules: {len(rules['ruled_ids'])} ruled, records_hash {rules['records_hash']}\n"
                    f"  ruled: {' '.join(rules['ruled_ids'])}"
                )
    return 1 if failed else 0


def _main(
    seeds_path: str,
    api_url: str,
    base_url: str | None,
    pool_path: str | None,
    mmlu_pro_term: bool = False,
    mcq_term: bool = False,
    stage_rules: bool = False,
) -> int:
    with open(seeds_path) as f:
        seeds = json.load(f)
    rows = None
    if pool_path:
        with open(pool_path) as f:
            rows = json.load(f)
    urls = bucket_file_urls(base_url) if base_url else api_file_urls(api_url, seeds["tournament_id"])
    with tempfile.TemporaryDirectory() as scratch:
        status = run(seeds, urls, rows, scratch, stage_rules)
    if mmlu_pro_term:
        term = mmlu_pro_term_draw(seeds)
        print(
            f"mmlu_pro_term: {len(term['question_ids'])} items, seed {term['seed']}, set_hash {term['set_hash']}, "
            f"crown set left out {term['excluded_set_hash']}\n  ids: {' '.join(term['question_ids'])}"
        )
    if mcq_term:
        term = mcq_term_draw(seeds)
        print(
            f"mcq_term: {len(term['question_ids'])} items, seed {term['seed']}, set_hash {term['set_hash']}, "
            f"records_hash {term['records_hash']}, crown set left out {term['excluded_set_hash']}\n  "
            + " ".join(f"{qid}:{term['cells'][qid]}" for qid in term["question_ids"])
        )
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("seeds", help="the GET /cascade/pool-seeds response, as a file")
    parser.add_argument("--api-url", default=PUBLIC_API_URL, help="the public subnet API (default %(default)s)")
    parser.add_argument("--base-url", default=None, help="read the stage files from this public bucket url instead")
    parser.add_argument("--pool", help="stored pool rows to compare with (JSON list of stage, split, question_id)")
    parser.add_argument(
        "--mmlu-pro-term", action="store_true", help="also draw round 1's MMLU-Pro term items (loads MMLU-Pro from the hub)"
    )
    parser.add_argument(
        "--mcq-term",
        action="store_true",
        help="also draw round 1's MCQ term (MMLU-Pro from the hub, SuperGPQA or GPQA from its local file)",
    )
    parser.add_argument(
        "--stage-rules",
        action="store_true",
        help="also draw the maths and code splits' format rules: each split's ruled ids and records_hash",
    )
    args = parser.parse_args()
    sys.exit(_main(args.seeds, args.api_url, args.base_url, args.pool, args.mmlu_pro_term, args.mcq_term, args.stage_rules))


if __name__ == "__main__":
    main()
