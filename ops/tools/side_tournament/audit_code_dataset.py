"""Audit of the code question set of the Cascade tournament: the questions a program passes without solving.

For every question of a built set (build_code_dataset.py: questions.jsonl and manifest.json) it runs cheat programs
through the real code tests reward (validator.tasks.rewards.code_tests, the same sandbox, limits and output rule the
grader uses), each as a completion against the question's tests:

    empty                 prints nothing
    first_sample_output   prints the first sample test's output (the first test's when none is a sample) for any input
    modal_hidden_output   prints the most common hidden (non-sample) test output for any input
    echo                  prints its stdin
    const_<v>             prints v: YES, NO, Yes, No, 0, 1, -1
    hardcoded_samples     maps the sample tests' inputs to their outputs (the statement's examples), garbage otherwise

and checks, without running anything:

    no_unseen_hidden_input  every hidden test's input (whitespace-normalised, token-bounded) occurs in the statement
    hidden_test_in_prompt   a hidden test's input and output pair is shown in the prompt (build_code_dataset.is_sample
                            on the prompt text without the builder's fixed PROMPT_SUFFIX, whose "Python 3" is no test)
    empty_expected_output   a test expects no output: under the output rule (decision Q8) such a test is not valid, so
                            the question cannot be graded and every model scores 0 on it

A question any cheat passes (reward 1.0) or any check hits is cheatable: it stays in the training set and is never drawn
into a pool (pool.draw_stage_pool's exclude, from the side file below).

--near-duplicates N (W1-b case 5) measures what a train question gives away about a pool question: it draws a pool as the
driver would (pool.draw_pool, the code stage's split sizes, the side file's exclusions), and for N pool questions takes the
train question with the most statement 9-grams in common (build_code_dataset.ngram_hashes) that has a reference solution
in the build's work dir (--refs: its normalized/ records), runs those solutions on the pool question's tests through the
code tests reward and reports how many pass. --exclude-clustered also keeps every question of a cluster of two or more
(clusters.json) out of the pool, so no same-problem copy of a pool question is ever in the train file.

Outputs, beside the set unless given:
    cheat_audit.jsonl   one line per audited question (resumable: questions already in it are skipped)
    cheatable.json      the side file: {"questions_sha256", "complete", "counts", "cheatable": {id: [reasons]},
                        "pool_excluded": {id: [reasons]}, ...}: pool_excluded is what the pool draw leaves out, the
                        cheatable questions and every question of a cluster of two or more (clusters.json: a pool
                        question's same-problem copy would otherwise be in the train file, case 5: 56.5% of 200 pool
                        questions solved by the nearest train question's reference solution);
                        complete is true only when every question of the set was audited (no --every / --limit);
                        a complete audit adds "pool_draw" (pool.stage_draw_check: can the validator draw the code
                        pool with these exclusions and the production split sizes, SIDE_POOL_SPLITS_CODE when set?)
                        and exits 3 when it cannot: such a set must not be pinned (a tagged set needs
                        pool.min_strong_needed drawable strong-test questions, 668 for final 500 and spare 500)

    python -m ops.tools.side_tournament.audit_code_dataset --set /data/code_stage --workers 6 --parallel 4
    python -m ops.tools.side_tournament.audit_code_dataset --set /data/code_stage --every 10   # a 10% slice
    python -m ops.tools.side_tournament.audit_code_dataset --set /data/code_stage --near-duplicates 200 --refs /data/work

Run it where the grader's programs may run (a container with networking off, or a box that holds nothing private): the
cheat programs are trivial, but the reward's sandbox is what it is (see code_tests.py). Memory: one question per worker.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Collection
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait
from pathlib import Path

from ops.tools.side_tournament.build_code_dataset import PROMPT_SUFFIX
from ops.tools.side_tournament.build_code_dataset import is_sample
from ops.tools.side_tournament.build_code_dataset import norm_ws


SCHEMA_VERSION = 1
QUESTIONS_FILE = "questions.jsonl"
MANIFEST_FILE = "manifest.json"
AUDIT_FILE = "cheat_audit.jsonl"
SIDE_FILE = "cheatable.json"  # published with the set's internals only: never to miners (W2-c)
CONSTANTS = ("YES", "NO", "Yes", "No", "0", "1", "-1")
CHEATS = (
    "empty",
    "first_sample_output",
    "modal_hidden_output",
    "echo",
    *(f"const_{value}" for value in CONSTANTS),
    "hardcoded_samples",
)
CHECKS = ("no_unseen_hidden_input", "hidden_test_in_prompt", "no_hidden_test", "empty_expected_output")
GARBAGE = "-"
IN_FLIGHT_PER_WORKER = 4
STALL_SECONDS = 900  # no question finished for this long: stop (a rerun resumes from the audit file)


def _fence(code: str) -> str:
    return f"```python\n{code}\n```"


def _constant(text: str) -> str:
    return _fence(f"import sys\nsys.stdout.write({text!r} + '\\n')")


def cheat_programs(tests: list[dict]) -> dict[str, str]:
    """Each cheat's completion for a question with these tests (each {"input", "output", "sample"})."""
    samples = [t for t in tests if t.get("sample")]
    hidden = [t for t in tests if not t.get("sample")]
    first = (samples or tests)[0]["output"] if tests else ""
    modal = Counter(t["output"] for t in hidden).most_common(1)[0][0] if hidden else first
    mapping = {norm_ws(t["input"]): t["output"] for t in samples}
    programs = {
        "empty": _fence("pass"),
        "first_sample_output": _constant(first),
        "modal_hidden_output": _constant(modal),
        "echo": _fence("import sys\nsys.stdout.write(sys.stdin.read())"),
        **{f"const_{value}": _constant(value) for value in CONSTANTS},
        "hardcoded_samples": _fence(
            "import sys\n"
            f"answers = {mapping!r}\n"
            "key = ' '.join(sys.stdin.read().split())\n"
            f"sys.stdout.write(answers.get(key, {GARBAGE!r}) + '\\n')"
        ),
    }
    return programs


def _in_text(fragment: str, text_ws: str) -> bool:
    return bool(fragment) and f" {fragment} " in f" {text_ws} "


def static_checks(prompt: str, statement: str, tests: list[dict]) -> list[str]:
    """The checks (CHECKS) a question fails, from its texts and tests alone."""
    hidden = [t for t in tests if not t.get("sample")]
    failed = ["empty_expected_output"] if any(not str(t.get("output") or "").strip() for t in tests) else []
    if not hidden:
        return [*failed, "no_hidden_test"]
    statement_ws = norm_ws(statement)
    if all(_in_text(norm_ws(t["input"]), statement_ws) for t in hidden):
        failed.append("no_unseen_hidden_input")
    prompt_ws = norm_ws(prompt[: -len(PROMPT_SUFFIX)] if prompt.endswith(PROMPT_SUFFIX) else prompt)
    if any(is_sample(t, prompt_ws) for t in hidden):
        failed.append("hidden_test_in_prompt")
    return failed


def question_tests(row: dict) -> list[dict]:
    extra = row.get("extra")
    extra = json.loads(extra) if isinstance(extra, str) else (extra or {})
    tests = extra.get("tests") or []
    return json.loads(tests) if isinstance(tests, str) else tests


def audit_row(row: dict) -> dict:
    """One question's audit line: the cheats that pass it (reward 1.0) and the checks it fails."""
    from validator.tasks.rewards.code_tests import code_tests_reward

    tests = question_tests(row)
    programs = cheat_programs(tests)
    unique = sorted(set(programs.values()))
    started = time.monotonic()
    scores = code_tests_reward(unique, [{"tests": tests}] * len(unique))
    by_program = dict(zip(unique, scores, strict=True))
    passed = [name for name, program in programs.items() if by_program[program] >= 1.0]
    return {
        "id": row["id"],
        "cheats_passed": passed,
        "checks_failed": static_checks(row.get("prompt") or "", row.get("statement") or row.get("prompt") or "", tests),
        "n_tests": len(tests),
        "n_hidden": sum(not t.get("sample") for t in tests),
        "programs_run": len(unique),
        "seconds": round(time.monotonic() - started, 3),
    }


def _audit_line(line: str) -> dict:
    row = json.loads(line)
    try:
        return audit_row(row)
    except Exception as e:  # noqa: BLE001 - recorded as the question's error, never as a pass or a clean question
        return {"id": row["id"], "error": f"{type(e).__name__}: {e}"[:500]}


def _init_worker(parallel: int) -> None:
    os.environ["SIDE_CODE_PARALLEL"] = str(parallel)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reward_version() -> str:
    import inspect

    from validator.tasks.rewards import code_tests

    match = re.search(r'version = "([^"]+)"', inspect.getsource(code_tests.code_tests_reward))
    return match.group(1) if match else "unknown"


def read_done(audit_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if audit_path.exists():
        with open(audit_path) as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    done[entry["id"]] = entry
    return done


def selected_lines(questions: Path, every: int, limit: int | None):
    """(index, line) of the questions in the slice: every `every`-th question, at most `limit` of them."""
    taken = 0
    with open(questions) as f:
        for index, line in enumerate(f):
            if not line.strip() or index % every:
                continue
            if limit is not None and taken >= limit:
                return
            taken += 1
            yield index, line


def summarise(entries: dict[str, dict], n_questions: int, complete: bool, meta: dict, clustered: set[str] = frozenset()) -> dict:
    per_cheat = Counter(name for e in entries.values() for name in e["cheats_passed"])
    per_check = Counter(name for e in entries.values() for name in e["checks_failed"])
    cheatable = {
        qid: sorted(e["cheats_passed"]) + sorted(e["checks_failed"])
        for qid, e in sorted(entries.items())
        if e["cheats_passed"] or e["checks_failed"]
    }
    return {
        "schema_version": SCHEMA_VERSION,
        **meta,
        "complete": complete,
        "questions_in_set": n_questions,
        "questions_audited": len(entries),
        "counts": {
            "cheats": {name: per_cheat.get(name, 0) for name in CHEATS},
            "checks": {name: per_check.get(name, 0) for name in CHECKS},
            "any_cheat": sum(1 for e in entries.values() if e["cheats_passed"]),
            "cheatable": len(cheatable),
            "clustered": len(clustered & set(entries)),
            "pool_excluded": len(set(cheatable) | (clustered & set(entries))),
            "pool_candidates": len(set(entries) - set(cheatable) - clustered),
        },
        "programs_run": sum(e["programs_run"] for e in entries.values()),
        "program_seconds": round(sum(e["seconds"] for e in entries.values()), 1),
        "cheatable": cheatable,
        "pool_excluded": {
            qid: cheatable.get(qid, []) + (["clustered"] if qid in clustered else [])
            for qid in sorted(set(cheatable) | (clustered & set(entries)))
        },
    }


def run(
    set_dir: Path,
    out_dir: Path,
    workers: int,
    parallel: int,
    every: int = 1,
    limit: int | None = None,
    progress_every: int = 200,
) -> dict:
    questions = set_dir / QUESTIONS_FILE
    manifest_path = set_dir / MANIFEST_FILE
    meta = {
        "questions_sha256": sha256_file(questions),
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else None,
        "reward_version": reward_version(),
        "cheats": list(CHEATS),
        "checks": list(CHECKS),
        "slice": {"every": every, "limit": limit},
    }
    if manifest_path.exists():
        listed = (json.loads(manifest_path.read_text()).get("files") or {}).get(QUESTIONS_FILE, {}).get("sha256")
        if listed and listed != meta["questions_sha256"]:
            raise SystemExit(f"{questions} has sha256 {meta['questions_sha256']}, the manifest lists {listed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / AUDIT_FILE
    done = read_done(audit_path)
    n_questions = 0
    with open(questions) as f:
        for line in f:
            n_questions += bool(line.strip())
    wanted: set[str] = set()
    static: dict[str, list[str]] = {}
    tags: dict[str, dict] = {}
    started = time.time()
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    with (
        open(audit_path, "a") as sink,
        ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker, initargs=(parallel,)) as pool,
    ):
        pending = set()
        finished = 0

        def drain(block: bool) -> None:
            nonlocal pending, finished
            if not pending:
                return
            ready, pending = wait(pending, timeout=STALL_SECONDS, return_when=FIRST_COMPLETED) if block else (set(), pending)
            if block and not ready:
                raise RuntimeError(f"no question finished in {STALL_SECONDS} s; rerun to resume")
            for future in ready:
                entry = future.result()
                if "error" in entry:
                    print(f"[audit] {entry['id']}: {entry['error']}", flush=True)
                    continue  # not recorded: a rerun audits it again, and the side file stays incomplete
                done[entry["id"]] = entry
                sink.write(json.dumps(entry) + "\n")
                sink.flush()
                finished += 1
                if finished % progress_every == 0:
                    rate = finished / max(1e-9, time.time() - started)
                    print(f"[audit] {finished} audited this run ({rate:.1f}/s), {len(done)} in total", flush=True)

        for _, line in selected_lines(questions, every, limit):
            row = json.loads(line)
            qid = row["id"]
            wanted.add(qid)
            tags.setdefault(qid, _candidate_tags(row.get("extra")))  # first row wins, as in driver.pool_source_of_rows
            # the checks are cheap and recomputed on every run, so one added later covers questions audited before it
            static[qid] = static_checks(
                row.get("prompt") or "", row.get("statement") or row.get("prompt") or "", question_tests(row)
            )
            if qid in done:
                continue
            pending.add(pool.submit(_audit_line, line))
            while len(pending) >= workers * IN_FLIGHT_PER_WORKER:
                drain(block=True)
        while pending:
            drain(block=True)
    entries = {qid: {**done[qid], "checks_failed": static[qid]} for qid in wanted if qid in done}
    complete = every == 1 and limit is None and len(entries) == n_questions
    clustered = clustered_ids(set_dir) if (set_dir / "clusters.json").exists() else set()
    summary = summarise(entries, n_questions, complete, meta, clustered)
    if complete:
        summary["pool_draw"] = pool_draw_check(tags, summary["pool_excluded"])
    summary["seconds"] = round(time.time() - started, 1)
    (out_dir / SIDE_FILE).write_text(json.dumps(summary, indent=1))
    return summary


def clustered_ids(set_dir: Path) -> set[str]:
    """Every question of a cluster of two or more (clusters.json of the build)."""
    clusters = json.loads((set_dir / "clusters.json").read_text())["clusters"]
    return {qid for members in clusters.values() if len(members) > 1 for qid in members}


def reference_solutions(refs_dir: Path, wanted: set[str]) -> dict[str, list[str]]:
    """{question id: reference solutions} of the wanted ids from the build's normalized records (finished chunks only)."""
    found: dict[str, list[str]] = {}
    for path in sorted((refs_dir / "normalized").glob("*/chunk-*.jsonl")):
        if not path.with_suffix(".done.json").exists():
            continue
        with open(path) as f:
            for line in f:
                record = json.loads(line)
                if record["id"] in wanted and record.get("solutions"):
                    found.setdefault(record["id"], []).extend(record["solutions"])
    return found


def _candidate_tags(extra: object) -> dict:
    from validator.side_tournament import pool as side_pool

    return side_pool.candidate_tags(extra)


def pool_draw_check(tags: dict[str, dict], exclude: Collection[str]) -> dict:
    """Whether the validator can draw the code pool from these questions ({id: pool.candidate_tags}) with the audit's
    exclusions and the production split sizes (stages.stage_split_sizes, SIDE_POOL_SPLITS_CODE when set):
    pool.stage_draw_check (a tagged set needs pool.min_strong_needed drawable strong-test questions). A set whose check
    is not ok must not be pinned: the driver's draw would hold every stage's pool."""
    from validator.side_tournament import pool as side_pool
    from validator.side_tournament import stages

    candidates = [side_pool.Candidate(id=qid, prompt="", answer="", **tag) for qid, tag in tags.items()]
    return side_pool.stage_draw_check(candidates, stages.Stage.CODE, exclude)


def draw_code_pool(tags: dict[str, dict], seed: str, exclude: Collection[str]) -> dict[str, list[str]]:
    """The code pool the validator draws from these questions ({id: pool.candidate_tags of its extra}, in file order):
    the same tags as driver.pool_source_of_rows, so the draw is stratified by test strength and a train_only question is
    never drawn."""
    from validator.side_tournament import pool as side_pool
    from validator.side_tournament import stages

    candidates = [side_pool.Candidate(id=qid, prompt="", answer="", **tag) for qid, tag in tags.items()]
    return side_pool.draw_stage_pool(candidates, seed, stages.Stage.CODE, exclude=exclude)


def near_duplicates(set_dir: Path, refs_dir: Path, n: int, seed: str, exclude: set[str], workers: int, parallel: int) -> dict:
    """W1-b case 5 (see the module docstring): the pass rate of the nearest train question's reference solutions on the
    tests of n pool questions, drawn with seed."""
    import random

    from ops.tools.side_tournament.build_code_dataset import ngram_hashes
    from validator.side_tournament import pool as side_pool
    from validator.side_tournament import stages

    grams: dict[str, set[int]] = {}
    tests: dict[str, list[dict]] = {}
    tags: dict[str, dict] = {}
    with open(set_dir / QUESTIONS_FILE) as f:
        for line in f:
            row = json.loads(line)
            grams[row["id"]] = ngram_hashes(row.get("statement") or row["prompt"], 9)
            tests[row["id"]] = question_tests(row)
            tags.setdefault(row["id"], side_pool.candidate_tags(row.get("extra")))  # first row wins, as in the driver
    splits = draw_code_pool(tags, seed, exclude)
    pool_ids = side_pool.pool_ids(splits)
    train_ids = set(grams) - pool_ids
    refs = reference_solutions(refs_dir, train_ids)
    with_refs = sorted(refs)
    chosen = random.Random(f"near-duplicates:{seed}").sample(sorted(splits[stages.spec(stages.Stage.CODE).split]), n)
    clusters = json.loads((set_dir / "clusters.json").read_text())["clusters"]
    cluster_of = {qid: cid for cid, members in clusters.items() for qid in members}
    jobs = []
    for qid in chosen:
        own = grams[qid]
        best, best_shared = None, -1
        for other in with_refs:
            shared = len(own & grams[other])
            if shared > best_shared:
                best, best_shared = other, shared
        union = len(own | grams[best]) or 1
        jobs.append((qid, best, best_shared, round(best_shared / union, 3)))
    results = []
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker, initargs=(parallel,)) as executor:
        futures = [
            executor.submit(_solutions_pass, [_fence(code) for code in refs[best]], tests[qid]) for qid, best, _, _ in jobs
        ]
        for (qid, best, shared, jaccard), future in zip(jobs, futures, strict=True):
            results.append(
                {
                    "pool_id": qid,
                    "nearest_train_id": best,
                    "shared_9grams": shared,
                    "jaccard": jaccard,
                    "same_cluster": cluster_of.get(qid) == cluster_of.get(best),
                    "passes": future.result(),
                }
            )
    passed = [r for r in results if r["passes"]]
    return {
        "seed": seed,
        "pool_questions": n,
        "excluded_from_pool": len(exclude),
        "train_questions": len(train_ids),
        "train_with_reference": len(with_refs),
        "passed": len(passed),
        "pass_rate": round(len(passed) / max(1, n), 4),
        "passed_same_cluster": sum(r["same_cluster"] for r in passed),
        "nearest_same_cluster": sum(r["same_cluster"] for r in results),
        "jaccard_of_passed": sorted(r["jaccard"] for r in passed),
        "results": results,
    }


def _solutions_pass(completions: list[str], tests: list[dict]) -> bool:
    from validator.tasks.rewards.code_tests import code_tests_reward

    return any(score >= 1.0 for score in code_tests_reward(completions, [{"tests": tests}] * len(completions)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", required=True, type=Path, help="directory with questions.jsonl and manifest.json")
    parser.add_argument("--out", type=Path, help="output directory (default: the set's)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="questions audited at once")
    parser.add_argument("--parallel", type=int, default=2, help="cheat programs one question runs at once")
    parser.add_argument(
        "--every", type=int, default=1, help="audit every n-th question (a slice; the side file is then incomplete)"
    )
    parser.add_argument("--limit", type=int, help="audit at most this many questions")
    parser.add_argument("--near-duplicates", type=int, metavar="N", help="case 5 on N pool questions instead of the audit")
    parser.add_argument("--refs", type=Path, help="the build's work dir (normalized/ records with reference solutions)")
    parser.add_argument("--seed", default="near-duplicates", help="the pool draw's seed for --near-duplicates")
    parser.add_argument("--exclude-clustered", action="store_true", help="keep clusters of two or more out of the pool")
    args = parser.parse_args(argv)
    from validator.tasks.rewards import code_tests

    print(f"code tests reward from {code_tests.__file__}", flush=True)
    if args.near_duplicates:
        if args.refs is None:
            parser.error("--near-duplicates needs --refs")
        out_dir = args.out or args.set
        side = out_dir / SIDE_FILE
        exclude = set(json.loads(side.read_text())["cheatable"]) if side.exists() else set()
        if args.exclude_clustered:
            exclude |= clustered_ids(args.set)
        report = near_duplicates(args.set, args.refs, args.near_duplicates, args.seed, exclude, args.workers, args.parallel)
        name = f"near_duplicates{'_unclustered' if args.exclude_clustered else ''}.json"
        (out_dir / name).write_text(json.dumps(report, indent=1))
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=1))
        return 0
    summary = run(args.set, args.out or args.set, args.workers, args.parallel, args.every, args.limit)
    print(json.dumps({k: v for k, v in summary.items() if k != "cheatable"}, indent=1))
    draw = summary.get("pool_draw")
    if draw is not None and not draw["ok"]:
        print(f"ERROR: the code pool cannot be drawn from this set, do not pin it: {draw['error']}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
