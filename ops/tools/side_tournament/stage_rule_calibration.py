"""The paired calibration of the maths and code stages' format rules (the design's section 12): information only.

On one model (round 2's start model by default), ITEMS questions of the stage's pool file are asked twice, plain (the
question as the stage asks it, graded by the stage grader alone) and ruled (the same question with rules drawn as the
tournament draws them, validator/side_tournament/stage_rules.rule_question, seeded by --seed: a calibration seed, never a
tournament's), with the stage's system prompt and the eval path's decoding, 4 samples each. Grading: the stage's reward
with rules (validator/tasks/rewards/stage_rules.py) per sample, the stage grader's own score for the answer part, and per
rule the reward's own check on the samples whose answer is right.

Report, overall and per rule (the items carrying it, in either slot): n, P (plain answer rate: box right / all tests
passed), A (the answer rate under the rules), rule cost P - A and its paired standard error, the rules-held rate, and the
share of samples without a readable answer each way (maths: no closed \\boxed{}; code: no fenced block the grader can run),
tokens per sample each way and (code) grading seconds per sample each way. Bars (section 12), reported, never enforced:

    maths   A within ANSWER_BAR (0.03) of P; unread at most UNREAD_BAR (1 point) more than plain; per rule a held rate of
            at least HELD_BAR (0.5) and A no more than RULE_BAR (5 points) under P
    code    the same, own:max_lines and own:stdlib_only listed first; grading time per sample at most TIME_BAR (10%) up

A rule that fails a bar is flagged; a person changes stage_item_rules by hand. Nothing here changes a round.

Run (three steps; only the second needs a GPU box; code grading runs programs: run `grade` in the code grader's
container or any box where code_tests_reward's sandbox works):

    python -m ops.tools.side_tournament.stage_rule_calibration build --stage maths --pool pool.jsonl \\
        --seed calib-2027-01 --out calib-maths/ [--model REPO --revision SHA]
    python -m ops.tools.benchmarks.cascade_runner --job calib-maths/job.json --out calib-maths/out/
    python -m ops.tools.side_tournament.stage_rule_calibration grade --dir calib-maths/ [--json calib-maths/report.json]

The pool file is the stage's questions file (maths: pool.jsonl; code: questions.jsonl, only rows of tier main with tests
are drawn), rows with prompt and extra (JSON). Cost: 200 questions x 2 x 4 samples on one model, once per rule-list change.
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

from ops.tools.side_tournament import stage_item_rules as sir
from ops.tools.side_tournament.rule_cost_calibration import JOB_FILE
from ops.tools.side_tournament.rule_cost_calibration import OUT_DIR
from ops.tools.side_tournament.rule_cost_calibration import PAIRS_FILE
from ops.tools.side_tournament.rule_cost_calibration import PLAIN
from ops.tools.side_tournament.rule_cost_calibration import RULED


ITEMS = 200
ANSWER_BAR = 0.03
UNREAD_BAR = 0.01
HELD_BAR = 0.5
RULE_BAR = 0.05
TIME_BAR = 0.10
SENTINEL_ANSWER_ONLY = 0.5
JOB_TOURNAMENT = "stage-rule-calibration"
FIRST_RULES = {sir.CODE: ("own:max_lines", "own:stdlib_only")}  # section 12: looked at first


def calibration_seed(stage: str, seed: str) -> str:
    """The rule draw's seed of a calibration seed (never a tournament's pool seed)."""
    return hashlib.sha256(f"{JOB_TOURNAMENT}:{stage}:{seed}".encode()).hexdigest()


def read_pool(path: Path, stage: str) -> list[tuple[str, str, dict]]:
    """(id, prompt, extra) of every drawable question of a stage's questions file (JSON lines, streamed): maths rows with
    a gold answer, code rows with tests and not of tier train_only. The first row of an id counts."""
    from validator.side_tournament import stages

    key = stages.question_id_key(stage)
    out, seen = [], set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            extra = row.get("extra")
            extra = json.loads(extra) if isinstance(extra, str) else dict(extra or {})
            qid = extra.get(key)
            if qid is None or str(qid) in seen:
                continue
            seen.add(str(qid))
            if stage == sir.MATHS and extra.get("answer") in (None, ""):
                continue
            if stage == sir.CODE and (not extra.get("tests") or extra.get("tier") == "train_only"):
                continue
            out.append((str(qid), str(row["prompt"]), extra))
    return out


def stage_pairs(stage: str, rows: list[tuple[str, str, dict]], seed: str, n: int = ITEMS) -> list[dict]:
    """n questions (a draw seeded by the calibration seed), each asked plain and ruled. ValueError when there are fewer."""
    from validator.side_tournament import stage_rules

    by_id = {qid: (prompt, extra) for qid, prompt, extra in rows}
    if len(by_id) < n:
        raise ValueError(f"the {stage} pool has {len(by_id)} drawable questions, fewer than {n}")
    picked = random.Random(f"{JOB_TOURNAMENT}:{stage}:{seed}").sample(sorted(by_id), n)
    rule_seed = calibration_seed(stage, seed)
    out = []
    for qid in picked:
        prompt, extra = by_id[qid]
        ruled_prompt, ruled_extra, _ = stage_rules.rule_question(stage, rule_seed, qid, prompt, extra)
        ids = list(ruled_extra["instruction_ids"])
        out.append({
            "id": qid,
            "rule_ids": ids,
            "primary": ids[1] if stage == sir.CODE else ids[0],
            "plain": {"prompt": prompt, "extra": dict(extra)},
            "ruled": {"prompt": ruled_prompt, "extra": ruled_extra},
        })  # fmt: skip
    return out


def build_job(stage: str, pairs: list[dict], repo: str, revision: str, files: dict, samples: int):
    """The cascade_runner job: the ruled and the plain prompts as two benchmarks, the stage's system prompt, the eval
    path's decoding."""
    from ops.tools.benchmarks.cascade_runner import CrownJob
    from ops.tools.benchmarks.cascade_runner import JobBenchmark
    from ops.tools.benchmarks.cascade_runner import JobModel
    from validator.evaluation.grpo_generation import generation_settings
    from validator.side_tournament import gates
    from validator.side_tournament import stages

    ids = [pair["id"] for pair in pairs]
    digest = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()[:16]
    benchmarks = [
        JobBenchmark(
            name=side,
            seed_key=f"{JOB_TOURNAMENT}:{stage}:{digest}:{side}",
            samples_per_item=samples,
            question_ids=ids,
            prompts=[pair[side]["prompt"] for pair in pairs],
            system_prompt=stages.system_prompt(stage),
        )
        for side in (RULED, PLAIN)
    ]
    model = JobModel(label=f"calib:{repo}@{revision}", repo=repo, revision=revision, files=files, benchmarks=[RULED, PLAIN])
    return CrownJob(
        tournament_id=JOB_TOURNAMENT,
        original_model=gates.GATE_ORIGINAL_MODEL,
        settings=generation_settings(),
        models=[model],
        benchmarks=benchmarks,
    )


# ---- grading


def _samples(generation: dict, n_items: int) -> list[list[tuple[str | None, int]]]:
    """Per item and sample (the text the reward grades, or None for a looped or unfinished sample; its tokens)."""
    from validator.evaluation.code_grading import CodeGeneration
    from validator.evaluation.grpo_generation import answer_text

    parsed = CodeGeneration.model_validate(generation)
    if len(parsed.samples) != n_items:
        raise ValueError(f"{len(parsed.samples)} generated items for {n_items}")
    out = []
    for samples in parsed.samples:
        row = []
        for sample in samples:
            graded = sample.as_sample()
            row.append((None if graded.scores_zero else answer_text(graded.text), int(sample.n_tokens)))
        out.append(row)
    return out


def _graders(stage: str):
    """(the stage grader, the rules reward's parts)."""
    from validator.tasks.rewards.code_tests import code_tests_reward
    from validator.tasks.rewards.math_answer import math_boxed_answer_reward
    from validator.tasks.rewards.stage_rules import code_rules_reward
    from validator.tasks.rewards.stage_rules import math_rules_reward

    if stage == sir.MATHS:
        return math_boxed_answer_reward, math_rules_reward([], _parts=True)
    return code_tests_reward, code_rules_reward([], _parts=True)


def _readable(stage: str, text: str | None, parts: dict) -> bool:
    """Whether the reply holds an answer the grader reads at all: maths a closed \\boxed{}; code a fenced block."""
    if text is None:
        return False
    if stage == sir.MATHS:
        return parts["box_span"](text) is not None
    from validator.tasks.rewards.code_tests import fenced_blocks

    return bool(fenced_blocks(text))


def _grade(grader, texts: list[str | None], extra: dict) -> tuple[list[float], float]:
    """The grader's score per sample (0 for None) and the seconds per graded sample."""
    live = [t for t in texts if t is not None]
    start = time.perf_counter()
    scores = iter(grader(live, extra_data=[extra] * len(live)) if live else [])
    seconds = (time.perf_counter() - start) / len(live) if live else 0.0
    return [0.0 if t is None else float(next(scores)) for t in texts], seconds


def grade_pairs(stage: str, pairs: list[dict], ruled: list, plain: list) -> list[dict]:
    """Per item: p (plain answer rate), a (the answer rate under the rules), f (right and every rule held), per rule the
    samples it held on among the right ruled ones, unread samples, tokens and grading seconds each way."""
    grader, parts = _graders(stage)
    out = []
    for pair, ruled_row, plain_row in zip(pairs, ruled, plain):
        ruled_extra = {**pair["ruled"]["extra"], "answer_only": SENTINEL_ANSWER_ONLY}
        ruled_texts, plain_texts = [t for t, _ in ruled_row], [t for t, _ in plain_row]
        plain_scores, plain_s = _grade(grader, plain_texts, pair["plain"]["extra"])
        answer_scores, ruled_s = _grade(grader, ruled_texts, ruled_extra)
        held: dict[str, int] = {rule_id: 0 for rule_id in pair["rule_ids"]}
        full = 0
        for text, score in zip(ruled_texts, answer_scores):
            if text is None or score != 1.0:
                continue
            results = parts["rule_results"](text, ruled_extra)
            full += int(parts["rules_hold"](text, ruled_extra))
            for rule_id, ok in results.items():
                held[rule_id] += int(ok)
        n = len(ruled_texts) or 1
        out.append({
            "id": pair["id"],
            "rule_ids": list(pair["rule_ids"]),
            "primary": pair["primary"],
            "p": sum(plain_scores) / (len(plain_scores) or 1),
            "a": sum(s == 1.0 for s in answer_scores) / n,
            "f": full / n,
            "answered": sum(s == 1.0 and t is not None for t, s in zip(ruled_texts, answer_scores)),
            "held": held,
            "plain_unread": sum(not _readable(stage, t, parts) for t in plain_texts),
            "ruled_unread": sum(not _readable(stage, t, parts) for t in ruled_texts),
            "plain_tokens": sum(k for _, k in plain_row),
            "ruled_tokens": sum(k for _, k in ruled_row),
            "plain_seconds": plain_s,
            "ruled_seconds": ruled_s,
            "samples": len(ruled_texts),
        })  # fmt: skip
    return out


def _stats(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0, "plain_mean": None, "ruled_answer_mean": None, "all_held_mean": None, "rule_cost": None, "se": None}
    diffs = [row["p"] - row["a"] for row in rows]
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    return {
        "n": n,
        "plain_mean": sum(row["p"] for row in rows) / n,
        "ruled_answer_mean": sum(row["a"] for row in rows) / n,
        "all_held_mean": sum(row["f"] for row in rows) / n,
        "rule_cost": mean,
        "se": math.sqrt(var / n),
    }


def report(stage: str, graded: list[dict]) -> dict:
    """The calibration's numbers and the section 12 bars (information only)."""
    overall = _stats(graded)
    samples = sum(r["samples"] for r in graded) or 1
    unread = {PLAIN: sum(r["plain_unread"] for r in graded) / samples, RULED: sum(r["ruled_unread"] for r in graded) / samples}
    tokens = {PLAIN: sum(r["plain_tokens"] for r in graded) / samples, RULED: sum(r["ruled_tokens"] for r in graded) / samples}
    seconds = {
        PLAIN: sum(r["plain_seconds"] for r in graded) / (len(graded) or 1),
        RULED: sum(r["ruled_seconds"] for r in graded) / (len(graded) or 1),
    }
    rules = {}
    for rule_id in sorted({rule_id for r in graded for rule_id in r["rule_ids"]}):
        rows = [r for r in graded if rule_id in r["rule_ids"]]
        stats = _stats(rows)
        answered = sum(r["answered"] for r in rows)
        held_rate = sum(r["held"].get(rule_id, 0) for r in rows) / answered if answered else None
        stats.update(
            primary_n=sum(r["primary"] == rule_id for r in rows),
            held_rate=held_rate,
            flagged=bool(
                (held_rate is not None and held_rate < HELD_BAR)
                or (stats["rule_cost"] is not None and stats["rule_cost"] > RULE_BAR)
            ),
        )
        rules[rule_id] = stats
    bars = {
        "answer": overall["rule_cost"] is not None and overall["rule_cost"] <= ANSWER_BAR,
        "unread": unread[RULED] - unread[PLAIN] <= UNREAD_BAR,
    }
    if stage == sir.CODE:
        bars["grading_time"] = seconds[RULED] <= seconds[PLAIN] * (1 + TIME_BAR) if seconds[PLAIN] else True
    return {
        "stage": stage,
        "overall": overall,
        "bars": bars,
        "flagged_rules": sorted(rule_id for rule_id, stats in rules.items() if stats["flagged"]),
        "first_rules": list(FIRST_RULES.get(stage, ())),
        "rules": rules,
        "unread": unread,
        "tokens_per_sample": tokens,
        "grading_seconds_per_sample": seconds,
        "information_only": True,
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def render(result: dict) -> str:
    overall = result["overall"]
    lines = [
        f"{result['stage']} rule calibration (information only: nothing is blocked and no rule weight changes)",
        f"overall: n {overall['n']}, P {_fmt(overall['plain_mean'])}, A {_fmt(overall['ruled_answer_mean'])}, "
        f"cost {_fmt(overall['rule_cost'])} (se {_fmt(overall['se'])})",
        "bars: " + ", ".join(f"{name} {'within' if ok else 'OVER'}" for name, ok in result["bars"].items()),
        f"unread: plain {result['unread'][PLAIN]:.3f}, ruled {result['unread'][RULED]:.3f}; tokens per sample: plain "
        f"{result['tokens_per_sample'][PLAIN]:.0f}, ruled {result['tokens_per_sample'][RULED]:.0f}",
        f"flagged rules: {', '.join(result['flagged_rules']) or 'none'}",
        "",
        "| rule | n (primary) | P | A | cost | se | held | flag |",
        "|" + " --- |" * 8,
    ]
    first = result["first_rules"]
    order = sorted(result["rules"].items(), key=lambda item: (item[0] not in first, -(item[1]["rule_cost"] or 0.0)))
    for rule_id, stats in order:
        lines.append(
            f"| {rule_id} | {stats['n']} ({stats['primary_n']}) | {_fmt(stats['plain_mean'])} | "
            f"{_fmt(stats['ruled_answer_mean'])} | {_fmt(stats['rule_cost'])} | {_fmt(stats['se'])} | "
            f"{_fmt(stats['held_rate'])} | {'FLAG' if stats['flagged'] else ''} |"
        )
    return "\n".join(lines)


def grade_dir(directory: Path, results_path: Path | None = None) -> dict:
    from ops.tools.benchmarks.cascade_runner import output_name

    saved = json.loads((directory / PAIRS_FILE).read_text())
    results = json.loads((results_path or directory / OUT_DIR / "results.json").read_text())
    if results.get("job_sha256") != saved["job_sha256"]:
        raise ValueError("the results file is not this build's job (job_sha256 differs)")
    pairs = saved["pairs"]
    ruled = _samples(results["generations"][output_name(0, RULED)], len(pairs))
    plain = _samples(results["generations"][output_name(0, PLAIN)], len(pairs))
    return report(saved["stage"], grade_pairs(saved["stage"], pairs, ruled, plain))


def main(argv: list[str] | None = None) -> int:
    from ops.tools.benchmarks.cascade_runner import job_sha256
    from ops.tools.side_tournament.rule_cost_calibration import _hub_files
    from validator.evaluation import constants as vcst
    from validator.side_tournament import rounds

    parser = argparse.ArgumentParser(description="Maths and code stage rule calibration (information only).")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the paired set and the cascade_runner job")
    build.add_argument("--stage", required=True, choices=sir.RULED_STAGES)
    build.add_argument("--pool", required=True, type=Path, help="the stage's questions file")
    build.add_argument("--seed", required=True, help="the calibration seed (any text; recorded)")
    build.add_argument("--out", required=True, type=Path)
    build.add_argument("--model", default=rounds.BASE_START_MODEL, help="default: the start model")
    build.add_argument("--revision", default=None, help="default: the hub's current revision, recorded in the job")
    build.add_argument("--items", type=int, default=ITEMS)
    build.add_argument("--samples", type=int, default=vcst.GRPO_EVAL_SAMPLES_PER_PROMPT)
    grade = sub.add_parser("grade", help="grade the generations and print the report")
    grade.add_argument("--dir", required=True, type=Path)
    grade.add_argument("--results", type=Path, default=None, help="default: <dir>/out/results.json")
    grade.add_argument("--json", type=Path, default=None, help="also write the full report here")
    args = parser.parse_args(argv)

    if args.command == "build":
        pairs = stage_pairs(args.stage, read_pool(args.pool, args.stage), args.seed, args.items)
        revision, files = _hub_files(args.model, args.revision)
        job = build_job(args.stage, pairs, args.model, revision, files, args.samples)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / JOB_FILE).write_text(job.model_dump_json())
        saved = {"stage": args.stage, "seed": args.seed, "model": args.model, "revision": revision,
                 "job_sha256": job_sha256(job), "pairs": pairs}  # fmt: skip
        (args.out / PAIRS_FILE).write_text(json.dumps(saved, ensure_ascii=False))
        print(f"{len(pairs)} items x 2 x {args.samples} samples; job {args.out / JOB_FILE} ({saved['job_sha256'][:16]})")
        return 0
    result = grade_dir(args.dir, args.results)
    print(render(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
