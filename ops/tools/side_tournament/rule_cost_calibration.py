"""The rule-cost calibration of round 1's answer-item rules (the paired-rules design, step 10): information only.

On one model (the start model by default), every item is asked twice, with its rules (ruled) and without (plain), and
rule cost = P - A is measured on the same items: P the plain copies' answer rate, A the answer rate under the rules.
Items: the MCQ draw of round 1 (gates.mcq_draw: MCQ_TERM_MMLU_PRO MMLU-Pro items outside the crown's set and MCQ_TERM_HARD
items of the harder source, 450 in all), every one of them asked both ways (gates._mcq_item ruled True and False: the
benchmark's prompt and grader for the plain copy), and CHECKABLE_ITEMS checkable IF questions drawn from the IF pool file
(the ruled row as the pool holds it; the plain copy is its base prompt with the plain answer sentence,
gates.plain_checkable_prompt). The draw is seeded by --seed (a calibration seed, never a tournament's).

Grading is answer_rules_reward per sample, as the eval path grades (validator/tasks/rewards/answer_rules.py; a looped or
unfinished sample scores 0). A ruled sample is graded with its answer-only credit set to 0.5, so its score says whether
the answer was right (> 0) and whether every rule held (1); the round's own 0.25 and 0.5 are not changed. Per rule, the
answer reader and the own: checks of answer_rules_reward(_parts=True) and the IFEval check tell which rule held on the
samples with a right answer, and the readers tell how often no answer could be read at all (the extraction check).

Report, overall, per part (each MCQ source, "mcq" for both, checkable) and per rule (the items carrying it, in either
slot): n, P, A, rule cost and its paired standard error, and per rule its held rate and whether it is a core rule
(answer_item_rules.CORE). Bars (Fable's): the overall cost at most OVERALL_BAR; a core rule whose cost is above
CORE_RULE_BAR is flagged. The report only says so: nothing is blocked, and no rule weight is changed by it (a person
changes answer_item_rules by hand). Honest limit: a rule on ~70 items has a standard error near 0.027, so only costs of
about 0.05 and more show per rule.

Run (three steps; only the second needs a GPU box):

    # 1. the paired set and the generation job (reads MMLU-Pro and SuperGPQA as the gates do, and the IF pool file;
    #    the model's weight hashes from the hub)
    python -m ops.tools.side_tournament.rule_cost_calibration build \\
        --if-pool pool.jsonl --seed calib-2027-01 --out calib/ [--model REPO --revision SHA]

    # 2. generation on a GPU box (a G.O.D checkout with the GRPO evaluator's requirements; the eval path's engine,
    #    decoding and seeds, 4 samples per item)
    python -m ops.tools.benchmarks.cascade_runner --job calib/job.json --out calib/out/

    # 3. grading and the report (CPU, stdlib graders): a table on stdout, the full numbers in report.json
    python -m ops.tools.side_tournament.rule_cost_calibration grade --dir calib/ [--json calib/report.json]

The IF pool file is the IF stage's pool.jsonl (content-service bucket side/datasets/if/<version>/pool.jsonl): rows with
prompt and extra (JSON), the checkable ones tagged extra.checkable. calib/pairs.json holds every item's two records and
the job's sha256; grade refuses a results file of another job. Cost: 1,200 questions x 4 samples on one model, once per
rule-list change.
"""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

from ops.tools.side_tournament import answer_item_rules as air


PAIRS_FILE = "pairs.json"
JOB_FILE = "job.json"
OUT_DIR = "out"
CHECKABLE_ITEMS = 150
OVERALL_BAR = 0.03  # the overall rule cost at most this
CORE_RULE_BAR = 0.05  # a core rule whose cost is above this is flagged
SENTINEL_ANSWER_ONLY = 0.5  # a ruled sample's score: 1 both, 0.5 answer only, 0 answer wrong
JOB_TOURNAMENT = "rule-cost-calibration"
PLAIN, RULED = "plain", "ruled"
CORE_RULE_IDS = frozenset(entry.rule_id for entry in air.CORE)


def calibration_base(seed: str) -> int:
    """The MCQ draw's base seed of a calibration seed (never a tournament's term_draw_seed)."""
    return int.from_bytes(hashlib.sha256(f"{JOB_TOURNAMENT}:{seed}".encode()).digest()[:8], "big")


def _split(record: dict) -> tuple[str, dict]:
    from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
    from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN

    return record[STANDARD_GRPO_PROMPT_COLUMN], json.loads(record[STANDARD_GRPO_EXTRA_COLUMN])


def mcq_pairs(seed: str, loaders=None, hard_source: str | None = None) -> list[dict]:
    """Every item of the MCQ draw of the calibration seed, asked both ways."""
    from validator.side_tournament import gates

    base = calibration_base(seed)
    chosen, _ = gates.mcq_draw(base, loaders, hard_source)
    out = []
    for item, source, _ in chosen:
        plain = _split(gates._mcq_item(item, source, False, base)[0])
        ruled = _split(gates._mcq_item(item, source, True, base)[0])
        out.append(_pair(item.id, source, plain, ruled))
    return out


def _pair(qid: str, part: str, plain: tuple[str, dict], ruled: tuple[str, dict]) -> dict:
    ids = list(ruled[1].get("instruction_ids") or [])
    return {
        "id": qid,
        "part": part,
        "rule_ids": ids,
        "primary": ids[0] if ids else None,
        "plain": {"prompt": plain[0], "extra": plain[1]},
        "ruled": {"prompt": ruled[0], "extra": ruled[1]},
    }


def read_checkable(path: Path) -> list[tuple[str, str, dict]]:
    """(id, prompt, extra) of every checkable question of an IF pool file (JSON lines, streamed)."""
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            extra = row.get("extra")
            extra = json.loads(extra) if isinstance(extra, str) else (extra or {})
            if extra.get("checkable") is True and extra.get("stem") and extra.get("instruction_ids"):
                out.append((str(extra.get("id") or row.get("id")), str(row["prompt"]), extra))
    return out


def checkable_pairs(rows: list[tuple[str, str, dict]], seed: str, n: int = CHECKABLE_ITEMS) -> list[dict]:
    """n checkable questions (a draw seeded by the calibration seed), each asked both ways. ValueError when the file
    has fewer."""
    from validator.side_tournament import gates

    by_id = {qid: (prompt, extra) for qid, prompt, extra in rows}
    if len(by_id) < n:
        raise ValueError(f"the IF pool has {len(by_id)} checkable questions, fewer than {n}")
    picked = random.Random(f"{JOB_TOURNAMENT}:{seed}:checkable").sample(sorted(by_id), n)
    out = []
    for qid in picked:
        prompt, extra = by_id[qid]
        plain = (gates.plain_checkable_prompt(extra["stem"]), gates.plain_checkable_extra(extra))
        out.append(_pair(qid, gates.CHECKABLE_PART, plain, (prompt, dict(extra))))
    return out


def build_job(pairs: list[dict], repo: str, revision: str, files: dict, samples: int):
    """The cascade_runner job: the model, and the ruled and the plain prompts as two benchmarks, the eval path's decoding."""
    from ops.tools.benchmarks.cascade_runner import CrownJob
    from ops.tools.benchmarks.cascade_runner import JobBenchmark
    from ops.tools.benchmarks.cascade_runner import JobModel
    from validator.evaluation.grpo_generation import generation_settings
    from validator.side_tournament import gates

    ids = [pair["id"] for pair in pairs]
    digest = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()[:16]
    benchmarks = [
        JobBenchmark(
            name=side,
            seed_key=f"{JOB_TOURNAMENT}:{digest}:{side}",
            samples_per_item=samples,
            question_ids=ids,
            prompts=[pair[side]["prompt"] for pair in pairs],
            system_prompt=None,  # as the gates' tasks (gates._gate_task) and the IF round task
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


def _reward():
    from validator.tasks.rewards.answer_rules import answer_rules_reward

    return answer_rules_reward


def _texts(generation: dict, n_items: int) -> list[list[str | None]]:
    """Per item and sample the text a reward grades (None: a looped or unfinished sample, scored 0 as the eval path does)."""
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
            row.append(None if graded.scores_zero else answer_text(graded.text))
        out.append(row)
    return out


def rule_held(text: str, extra: dict, parts: dict) -> dict[str, bool]:
    """rule id -> whether it held on a reply whose answer is right: own: rules by answer_rules_reward's own check (its
    _parts readers and own_checks, the grader's context), IFEval rules by if_checks one at a time."""
    from validator.tasks.rewards.if_checks import if_constraints_reward

    ids = list(extra.get("instruction_ids") or [])
    kwargs = list(extra.get("kwargs") or [None] * len(ids))
    kind = extra.get("answer_kind") or air.LETTER
    body = text.strip()
    picked, span = parts["pick"](body, extra, kind, ids)
    ctx = {
        "picked": picked,
        "span": span,
        "kind": kind,
        "ids": ids,
        "stem": extra.get("stem") or "",
        "options": [str(o) for o in (extra.get("options") or [])],
        "n_options": int(extra.get("n_options") or 10),
    }
    out = {}
    for rule_id, entry in zip(ids, kwargs):
        if rule_id.startswith(air.OWN_PREFIX):
            check = parts["own_checks"][rule_id][0]
            try:
                out[rule_id] = bool(check(body, entry or {}, ctx))
            except Exception:  # noqa: BLE001 - as the grader: a check that fails does not hold
                out[rule_id] = False
        else:
            row = {"instruction_ids": [rule_id], "kwargs": [entry], "content": extra.get("content", {})}
            out[rule_id] = if_constraints_reward([text], extra_data=[row])[0] == 1.0
    return out


def _read(text: str | None, extra: dict, parts: dict) -> bool:
    """Whether the answer reader finds any answer in the reply (right or wrong)."""
    if text is None:
        return False
    ids = list(extra.get("instruction_ids") or [])
    return parts["pick"](text.strip(), extra, extra.get("answer_kind") or air.LETTER, ids)[0] is not None


def grade_pairs(pairs: list[dict], ruled_texts: list[list[str | None]], plain_texts: list[list[str | None]]) -> list[dict]:
    """Per item: p (plain answer rate), a (answer rate under the rules), f (answer right and every rule held), the
    samples with a right ruled answer, per rule the samples it held on among those, and the unread samples each way."""
    reward = _reward()
    parts = reward([], _parts=True)
    out = []
    for pair, ruled_row, plain_row in zip(pairs, ruled_texts, plain_texts):
        plain_extra = pair["plain"]["extra"]
        ruled_extra = {**pair["ruled"]["extra"], "answer_only": SENTINEL_ANSWER_ONLY}
        plain_scores = [0.0 if t is None else reward([t], extra_data=[plain_extra])[0] for t in plain_row]
        ruled_scores = [0.0 if t is None else reward([t], extra_data=[ruled_extra])[0] for t in ruled_row]
        right = [t for t, s in zip(ruled_row, ruled_scores) if s > 0 and t is not None]
        held: dict[str, int] = {rule_id: 0 for rule_id in pair["rule_ids"]}
        for text in right:
            for rule_id, ok in rule_held(text, ruled_extra, parts).items():
                held[rule_id] += int(ok)
        out.append({
            "id": pair["id"],
            "part": pair["part"],
            "rule_ids": list(pair["rule_ids"]),
            "primary": pair["primary"],
            "p": sum(plain_scores) / len(plain_scores) if plain_scores else 0.0,
            "a": sum(s > 0 for s in ruled_scores) / len(ruled_scores) if ruled_scores else 0.0,
            "f": sum(s == 1.0 for s in ruled_scores) / len(ruled_scores) if ruled_scores else 0.0,
            "answered": len(right),
            "held": held,
            "plain_unread": sum(not _read(t, plain_extra, parts) for t in plain_row),
            "ruled_unread": sum(not _read(t, ruled_extra, parts) for t in ruled_row),
            "samples": len(ruled_row),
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


def report(graded: list[dict]) -> dict:
    """The calibration's numbers and its bars (information only)."""
    from validator.side_tournament import gates

    overall = _stats(graded)
    parts = {part: _stats([r for r in graded if r["part"] == part]) for part in dict.fromkeys(r["part"] for r in graded)}
    mcq = [r for r in graded if r["part"] != gates.CHECKABLE_PART]
    if mcq:
        parts["mcq"] = _stats(mcq)
    rules = {}
    for rule_id in sorted({rule_id for r in graded for rule_id in r["rule_ids"]}):
        rows = [r for r in graded if rule_id in r["rule_ids"]]
        stats = _stats(rows)
        answered = sum(r["answered"] for r in rows)
        rule_samples = sum(r["samples"] for r in rows)
        core = rule_id in CORE_RULE_IDS
        stats.update(
            primary_n=sum(r["primary"] == rule_id for r in rows),
            held_rate=sum(r["held"].get(rule_id, 0) for r in rows) / answered if answered else None,
            ruled_unread=sum(r["ruled_unread"] for r in rows) / rule_samples if rule_samples else None,
            core=core,
            flagged=bool(core and stats["rule_cost"] is not None and stats["rule_cost"] > CORE_RULE_BAR),
        )
        rules[rule_id] = stats
    samples = sum(r["samples"] for r in graded) or 1
    return {
        "overall": overall,
        "overall_bar": OVERALL_BAR,
        "overall_within_bar": overall["rule_cost"] is not None and overall["rule_cost"] <= OVERALL_BAR,
        "core_rule_bar": CORE_RULE_BAR,
        "flagged_rules": sorted(rule_id for rule_id, stats in rules.items() if stats["flagged"]),
        "parts": parts,
        "rules": rules,
        "unread": {
            PLAIN: sum(r["plain_unread"] for r in graded) / samples,
            RULED: sum(r["ruled_unread"] for r in graded) / samples,
        },
        "information_only": True,
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def render(result: dict) -> str:
    """The report as text: the bars, then per part and per rule."""
    overall = result["overall"]
    lines = [
        "Rule-cost calibration (information only: nothing is blocked and no rule weight changes)",
        f"overall: n {overall['n']}, P {_fmt(overall['plain_mean'])}, A {_fmt(overall['ruled_answer_mean'])}, "
        f"rule cost {_fmt(overall['rule_cost'])} (se {_fmt(overall['se'])}); bar <= {result['overall_bar']}: "
        + ("within" if result["overall_within_bar"] else "OVER"),
        f"unread answers: plain {result['unread'][PLAIN]:.3f}, ruled {result['unread'][RULED]:.3f} of samples",
        f"core rules over {result['core_rule_bar']}: {', '.join(result['flagged_rules']) or 'none'}",
        "",
        "| part | n | P | A | cost | se |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, stats in result["parts"].items():
        lines.append(
            f"| {name} | {stats['n']} | {_fmt(stats['plain_mean'])} | {_fmt(stats['ruled_answer_mean'])} | "
            f"{_fmt(stats['rule_cost'])} | {_fmt(stats['se'])} |"
        )
    lines += ["", "| rule | core | n (primary) | P | A | cost | se | held | unread | flag |", "|" + " --- |" * 10]
    for rule_id, stats in sorted(result["rules"].items(), key=lambda item: -(item[1]["rule_cost"] or 0.0)):
        lines.append(
            f"| {rule_id} | {'yes' if stats['core'] else 'no'} | {stats['n']} ({stats['primary_n']}) | "
            f"{_fmt(stats['plain_mean'])} | {_fmt(stats['ruled_answer_mean'])} | {_fmt(stats['rule_cost'])} | "
            f"{_fmt(stats['se'])} | {_fmt(stats['held_rate'])} | {_fmt(stats['ruled_unread'])} | {'FLAG' if stats['flagged'] else ''} |"
        )
    return "\n".join(lines)


def grade_dir(directory: Path, results_path: Path | None = None) -> dict:
    """Grade a build directory's generations (out/results.json unless given) into the report. ValueError when the
    results are another job's."""
    from ops.tools.benchmarks.cascade_runner import output_name

    saved = json.loads((directory / PAIRS_FILE).read_text())
    results = json.loads((results_path or directory / OUT_DIR / "results.json").read_text())
    if results.get("job_sha256") != saved["job_sha256"]:
        raise ValueError("the results file is not this build's job (job_sha256 differs)")
    pairs = saved["pairs"]
    ruled = _texts(results["generations"][output_name(0, RULED)], len(pairs))
    plain = _texts(results["generations"][output_name(0, PLAIN)], len(pairs))
    return report(grade_pairs(pairs, ruled, plain))


def _hub_files(repo: str, revision: str | None) -> tuple[str, dict]:
    from huggingface_hub import HfApi

    from validator.side_tournament import lium

    revision = revision or HfApi().model_info(repo).sha
    return revision, lium.HUB_FILE_HASHES(repo, revision)


def main(argv: list[str] | None = None) -> int:
    from ops.tools.benchmarks.cascade_runner import job_sha256
    from validator.evaluation import constants as vcst
    from validator.side_tournament import rounds

    parser = argparse.ArgumentParser(description="Round 1 rule-cost calibration (information only).")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the paired set and the cascade_runner job")
    build.add_argument("--if-pool", required=True, type=Path, help="the IF stage's pool.jsonl")
    build.add_argument("--seed", required=True, help="the calibration seed (any text; recorded)")
    build.add_argument("--out", required=True, type=Path)
    build.add_argument("--model", default=rounds.BASE_START_MODEL, help="default: round 1's start model")
    build.add_argument("--revision", default=None, help="default: the hub's current revision, recorded in the job")
    build.add_argument("--hard-source", default=None, help="default: MCQ_TERM_HARD_SOURCE")
    build.add_argument("--samples", type=int, default=vcst.GRPO_EVAL_SAMPLES_PER_PROMPT)
    grade = sub.add_parser("grade", help="grade the generations and print the report")
    grade.add_argument("--dir", required=True, type=Path, help="the build directory")
    grade.add_argument("--results", type=Path, default=None, help="default: <dir>/out/results.json")
    grade.add_argument("--json", type=Path, default=None, help="also write the full report here")
    args = parser.parse_args(argv)

    if args.command == "build":
        pairs = mcq_pairs(args.seed, hard_source=args.hard_source)
        pairs += checkable_pairs(read_checkable(args.if_pool), args.seed)
        revision, files = _hub_files(args.model, args.revision)
        job = build_job(pairs, args.model, revision, files, args.samples)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / JOB_FILE).write_text(job.model_dump_json())
        saved = {"seed": args.seed, "model": args.model, "revision": revision, "job_sha256": job_sha256(job), "pairs": pairs}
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
