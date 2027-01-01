"""Recompute a completed Cascade tournament's stage pools from their published seeds and check them.

The seeds are published once the tournament is completed (GET /v1/cascade/pool-seeds?tournament_id=..., see
docs/miner_cascade.md). Each stage's pool is pool.draw_stage_pool(candidates, seed, stage, exclude): candidates are every
question of the stage's frozen question set (source_ref: its train and test file; code: its one questions file), exclude
the ids the draw left out (the code audit's exclusions and the benchmark overlaps, driver.load_stage_manifest_source).

    python -m ops.tools.side_tournament.recompute_pool_draw seeds.json [--pool pool.json]

seeds.json is the endpoint's response. The stage question sets are read with the validator's stage file access
(stage_data.stage_files; the IF and maths test files are not public). Checks, per stage: the source_ref and the sha256 of
the excluded ids match the published ones, and the split sizes match; prints the sha256 of each split's sorted ids. With
--pool (a JSON list of {"stage", "split", "question_id"} rows, e.g. an export of side_pool) the recomputed splits are also
compared with it. Exit 1 on any mismatch. Reads only; writes nothing.
"""

import argparse
import asyncio
import hashlib
import json
import sys
from collections.abc import Collection

from validator.side_tournament import pool
from validator.side_tournament import stages


class DrawMismatch(ValueError):
    """The recomputed draw does not match what was published or stored."""


def recompute_stage_draw(entry: dict, candidates: list[pool.Candidate], exclude: Collection[str]) -> dict[str, list[str]]:
    """The stage pool of a published seeds entry ({stage, seed, pool_excluded_sha256, split_sizes, ...}) drawn again from
    the stage's candidates and excluded ids. DrawMismatch when the excluded ids or the split sizes are not the
    published ones."""
    stage = stages.as_stage(entry["stage"])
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


async def _main(seeds_path: str, pool_path: str | None) -> int:
    from validator.side_tournament.driver import load_stage_manifest_source

    seeds = json.load(open(seeds_path))
    rows = json.load(open(pool_path)) if pool_path else None
    failed = False
    for entry in seeds["stages"]:
        stage = stages.as_stage(entry["stage"])
        source = await load_stage_manifest_source(None, stage)
        try:
            if source.source_ref != entry.get("source_ref"):
                used = entry.get("source_ref")
                raise DrawMismatch(f"{stage.value}: the question set is {source.source_ref}, the draw used {used}")
            splits = recompute_stage_draw(entry, source.candidates, source.pool_excluded)
            if rows is not None:
                compare_with_pool(stage.value, splits, rows)
        except DrawMismatch as e:
            print(f"MISMATCH {e}")
            failed = True
            continue
        for split, ids in splits.items():
            if ids:
                print(f"{stage.value} {split}: {len(ids)} questions, sha256 {split_sha256(ids)}")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("seeds", help="the GET /v1/cascade/pool-seeds response, as a file")
    parser.add_argument("--pool", help="stored pool rows to compare with (JSON list of stage, split, question_id)")
    args = parser.parse_args()
    sys.exit(asyncio.run(_main(args.seeds, args.pool)))


if __name__ == "__main__":
    main()
