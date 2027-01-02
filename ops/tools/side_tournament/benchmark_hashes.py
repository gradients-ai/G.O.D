"""Build the Cascade tournament's benchmark hash file (validator/side_tournament/contamination.HASHES_PATH).

The file holds the blake2b word n-gram hashes of every item of every crown benchmark (contamination.SCAN_BENCHMARKS), and
never their text: IFEval, maths (AIME 2026, HMMT Feb 2026, HMMT Nov 2025), BeyondAIME, LiveCodeBench, MMLU-Pro and
IFBench through their loaders (validator/side_tournament/gates.GATE_LOADERS, network and the datasets package needed),
TB2 from a local clone of its task repo (ops/tools/benchmarks/constants.TB2_DATASET): each task's instruction
(instruction.md, or the instruction of task.yaml) and its reference solution (solution/solve.sh, solution.sh).

    python -m ops.tools.side_tournament.benchmark_hashes --tb2-repo /data/terminal-bench-2 \\
        [--out validator/side_tournament/benchmark_ngrams.npz]

Commit the file it writes. Rebuild it when a benchmark's item set changes (a new LCB release, a new crown benchmark, a new
maths source). Without --tb2-repo the file has no TB2 n-grams (printed). Side effects: downloads the benchmark pools,
writes --out. GPQA and SuperGPQA are read from their pinned local files (ops/tools/benchmarks/gpqa.py, env SIDE_GPQA_PATH;
ops/tools/benchmarks/supergpqa.py, env SIDE_SUPERGPQA_PATH), never downloaded.

--add NAME[,NAME] adds benchmarks to the existing file instead (its other benchmarks' n-grams kept as they are; the new
benchmark's boilerplate n-grams are counted over its own items only; an n-gram already indexed keeps its owner):

    SIDE_GPQA_PATH=/data/gpqa/gpqa_extended.csv python -m ops.tools.side_tournament.benchmark_hashes --add gpqa
    SIDE_SUPERGPQA_PATH=/data/supergpqa/SuperGPQA-all.jsonl python -m ops.tools.side_tournament.benchmark_hashes --add supergpqa
"""

import argparse
from pathlib import Path

from ops.tools.benchmarks.common import BenchmarkItem


TB2_INSTRUCTION_FILES = ("instruction.md",)
TB2_SOLUTION_FILES = ("solution/solve.sh", "solution.sh")


def tb2_items(repo: str | Path) -> list[BenchmarkItem]:
    """One item per task directory of a TB2 clone (a directory holding an instruction), its prompt the instruction and
    the reference solution."""
    import yaml

    items = []
    for task in sorted(p for p in Path(repo).rglob("*") if p.is_dir() and ".git" not in p.parts):
        parts = []
        for name in TB2_INSTRUCTION_FILES:
            if (task / name).is_file():
                parts.append((task / name).read_text(encoding="utf-8", errors="ignore"))
        if not parts and (task / "task.yaml").is_file():
            spec = yaml.safe_load((task / "task.yaml").read_text(encoding="utf-8", errors="ignore")) or {}
            if isinstance(spec, dict) and spec.get("instruction"):
                parts.append(str(spec["instruction"]))
        if not parts:
            continue
        for name in TB2_SOLUTION_FILES:
            if (task / name).is_file():
                parts.append((task / name).read_text(encoding="utf-8", errors="ignore"))
        items.append(BenchmarkItem(id=str(task.relative_to(repo)), prompt="\n\n".join(parts)))
    return items


def build(tb2_repo: str | None, loaders: dict | None = None):
    from validator.side_tournament import contamination

    if loaders is None:
        from validator.side_tournament import gates

        loaders = gates.GATE_LOADERS
    pools = {}
    for name in contamination.SCAN_BENCHMARKS:
        if name == "tb2":
            if tb2_repo:
                pools[name] = tb2_items(tb2_repo)
        elif name in loaders:
            pools[name] = loaders[name]()
    return contamination.build_index(pools)


def add_benchmarks(index, pools: dict):
    """The index with these benchmarks' items added (contamination.build_index on them, merged)."""
    import numpy as np

    from validator.side_tournament import contamination

    names = tuple(index.names) + tuple(name for name in pools if name not in index.names)
    added = contamination.build_index(pools)
    codes = np.array([names.index(name) for name in added.names], dtype=np.uint8)
    new = ~np.isin(added.hashes, index.hashes)
    hashes = np.concatenate([index.hashes, added.hashes[new]])
    owners = np.concatenate([index.owners, codes[added.owners[new]]])
    order = np.argsort(hashes, kind="stable")
    return contamination.BenchmarkIndex(hashes[order], owners[order], names, {**index.items, **added.items})


def main() -> None:
    from validator.side_tournament import contamination

    parser = argparse.ArgumentParser(description="Build the Cascade tournament's benchmark n-gram hash file.")
    parser.add_argument("--tb2-repo", help="a local clone of the TB2 task repo")
    parser.add_argument("--out", default=str(contamination.HASHES_PATH))
    parser.add_argument("--add", help="comma list of benchmarks to add to the existing --out file")
    args = parser.parse_args()
    if args.add:
        from validator.side_tournament import gates

        names = [n.strip() for n in args.add.split(",") if n.strip()]
        index = add_benchmarks(contamination.load_index(args.out), {name: gates.GATE_LOADERS[name]() for name in names})
        contamination.save_index(index, args.out)
        print(f"Wrote {len(index)} n-gram hashes of {index.items} to {args.out}")
        return
    index = build(args.tb2_repo)
    contamination.save_index(index, args.out)
    print(f"Wrote {len(index)} n-gram hashes of {index.items} to {args.out}")
    if not args.tb2_repo:
        print("No --tb2-repo: the file has no TB2 n-grams.")


if __name__ == "__main__":
    main()
