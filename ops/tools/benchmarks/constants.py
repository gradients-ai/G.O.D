"""Every tunable of the benchmark gates, in one place. Scores are per-item values in [0, 1]; margins are in score units."""

# D6 default, waits on WanderingWeights
TB2_RUNS_PER_TASK = 5
# D6 default, waits on WanderingWeights
TB2_MARGIN = 0.03  # 3 points
# WanderingWeights, 2027-01-02: every problem of the maths pool (MATHS_SOURCES: 30 + 33 + 30 = 93); a draw takes all.
MATHS_PROBLEMS = 93
# D6 default, waits on WanderingWeights
MATHS_SAMPLES_PER_PROBLEM = 16
# D6 default, waits on WanderingWeights
MATHS_MARGIN = 0.02  # 2 points
# WanderingWeights, 2027-01-01 (the crown's BeyondAIME): ByteDance-Seed/BeyondAIME holds 100 problems; a draw takes all.
BEYOND_AIME_PROBLEMS = 100
# D6 default, waits on WanderingWeights
LCB_PROBLEMS = 100
# D6 default, waits on WanderingWeights
LCB_MARGIN = 0.02
# D6 default, waits on WanderingWeights
IFEVAL_PROMPTS = 300
# D6 default, waits on WanderingWeights
IFEVAL_MARGIN = 0.02
# Bot default (2027-01-01): every IFBench test item the checks support (294 of 300: words:start_verb is not implemented)
IFBENCH_PROMPTS = 300
# D6 default, waits on WanderingWeights
TB2_TASKS = 30  # tasks drawn from the pool for one final
# Bot default (2027-01-01): MMLU-Pro questions drawn per tournament (one eval shard of at most 500)
MMLU_PRO_QUESTIONS = 500
# Bot default: the margin the ops harness (run_benchmark_gates) records next to the lower bound
MMLU_PRO_MARGIN = 0.02

# Per benchmark: the paired 99% lower bound of (challenger - boss), recorded next to its margin. The bootstrap itself (99%,
# seeded) is validator.side_tournament.advance.accuracy_gap_lower_bound. It is reported per benchmark; the final's pass/fail is
# gates.uplift_rule below.

# The final gate (D6, WanderingWeights 2026-12-26): the average uplift (challenger mean - boss mean) over the benchmarks must be
# above 0, at most one benchmark may regress (uplift below 0), and that regression may be no larger than the benchmark's
# allowance. An allowance sits just above the benchmark's run-to-run noise, in score units ([0, 1]; 0.02 = 2 points).
BENCHMARK_ALLOWANCES = {
    # Derived, not measured on this gate's setup. Source: published run-to-run sd of 3.9 points over 5 runs of Affine-I-9B on
    # Terminal-Bench 2 (87 tasks, B300 table; our own 5-run measurement gave 2.5-4.5 points, team conclusion C67). Scaled to
    # TB2_TASKS = 30 tasks (x sqrt(87/30)) and to the difference of two 5-run means (x sqrt(2/5)): 3.9 x 1.70 x 0.63 = 4.2 points.
    # Replace with an A/A measurement on the gate's own draw.
    "tb2": 0.045,
    "lcb": 0.02,  # measure: A/A noise not yet measured (placeholder, 2 points)
    "maths": 0.02,  # measure: A/A noise not yet measured (placeholder, 2 points)
    "ifeval": 0.02,  # measure: A/A noise not yet measured (placeholder, 2 points)
}

# --- The side tournament's gates on the GRPO eval path (validator/side_tournament/gates.py, build plan C7) ---------------
# After rounds 1 and 2 (the round's winning candidate against the round's start model): gates.no_regression_rule (DP4:
# no gate benchmark may fall by more than its allowance). In the final (the challenger against the boss): gates.uplift_rule
# (D6: average uplift above 0, at most one regression, within its allowance) over the final's gate benchmarks. Items are
# scored by the absolute GRPO evaluator (k samples per item at its own decoding,
# validator.evaluation.constants.GRPO_EVAL_SAMPLES_PER_PROMPT), not by this harness's runners.
#
# The gate benchmarks per round (WanderingWeights, 2027-01-01): regression checks against the round's start model
# (stages.StageSpec.gate_benchmarks): R1 mmlu_pro; R2 heldout:if (a held-out slice of the IF stage's own pool); the final
# heldout:if and maths. Then the crown (WanderingWeights, 2027-01-01): the finalist against the boss's stored scores on
# the crown benchmarks (StageSpec.boss_benchmarks: ifeval, maths (AIME), beyond_aime, lcb, mmlu_pro, plus tb2
# (GATE_TB2_ENABLED) and ifbench (CROWN_SEVENTH_BENCHMARK): seven), each a paired head-to-head decided by the main tournaments'
# crown rule (validator/tournament/crown.py). The allowances below are for the regression gates; the crown uses its own.
#
# D6 limit (WanderingWeights 2026-12-26): a benchmark's allowance sits just above its run-to-run noise, the published
# figure where one exists, else measured. A float here is that figure. None: NOT MEASURED YET (placeholder): the gate uses
# the worst-case binomial noise of its own set (gates.noise_allowance: the sd of the difference of two means over n items
# with k samples each at p = 0.5, rounded up to GATE_ALLOWANCE_STEP), e.g. 500 MMLU-Pro items at k = 4: 1.6 -> 2 points;
# 30 AIME problems: 6.5 points. Replace each None with an A/A measurement on this eval path.
GATE_ALLOWANCES: dict[str, float | None] = {
    "tb2": BENCHMARK_ALLOWANCES["tb2"],  # derived from published run-to-run noise (see BENCHMARK_ALLOWANCES)
    "ifeval": None,  # placeholder: binomial bound, no published run-to-run figure for this checker
    "ifbench": None,  # placeholder: binomial bound, no published run-to-run figure for this checker
    "maths": None,  # placeholder: binomial bound
    "beyond_aime": None,  # placeholder: binomial bound
    "lcb": None,  # placeholder: binomial bound
    "mmlu_pro": None,  # placeholder: binomial bound (the MMLU-Pro paper's ~2 points is prompt sensitivity, not run-to-run)
    "heldout:if": None,  # placeholder: binomial bound (the IF stage's held-out gate slice)
    "heldout:maths": None,  # placeholder: binomial bound (the maths stage's held-out gate slice)
}
GATE_NOISE_SDS = 1.0  # placeholder: allowance = this many noise sds (then rounded up): "just above the noise"
GATE_ALLOWANCE_STEP = 0.005
# TB2 is a crown benchmark (team decision, 2027-01-01): on. It runs on its own Lium rental per model
# (validator.side_tournament.gates.tb2_runner: lium.LiumTB2Runner, which needs the Lium settings and CASCADE_TB2_SUITE_URL);
# without a runner TB2 fails the crown closed (beyond: no crown that week).
GATE_TB2_ENABLED = True
# The crown's 7th benchmark (team decision, 2027-01-01): IFBench, graded by validator/tasks/rewards/ifbench_checks.py.
# With TB2 the crown is over seven benchmarks, the main tournaments' crown rule (validator/tournament/constants.CROWN_TASKS).
CROWN_SEVENTH_BENCHMARK: str | None = "ifbench"
# The crown mismatch check (bot default, 2027-01-01; validator/side_tournament/final.crown_mismatch): a finalist that takes the
# crown with a large jump over the boss's stored crown scores, but no matching jump on the final's held-out gates (our own
# test splits, heldout:*, its uplift over the final's start model), is held for human review instead of crowned.
# A broad jump: the mean improvement over the crown benchmarks is at least CROWN_MISMATCH_MEAN_JUMP, and the held-out uplift
# is below CROWN_MISMATCH_HELDOUT_SHARE of it. A spike: one crown benchmark improves by at least CROWN_MISMATCH_SPIKE_JUMP
# and the held-out uplift is below CROWN_MISMATCH_SPIKE_HELDOUT_MIN. Score units ([0, 1]; 0.05 = 5 points).
CROWN_MISMATCH_MEAN_JUMP = 0.05
CROWN_MISMATCH_HELDOUT_SHARE = 0.25
CROWN_MISMATCH_SPIKE_JUMP = 0.10
CROWN_MISMATCH_SPIKE_HELDOUT_MIN = 0.01
# Bot default: a gate eval of one model that fails this many times (counted in the database, validator/side_tournament/
# gates.py attempt rows) fails a round's gate closed; in the final (park mode) the operators are alerted then, and the
# eval is retried with backoff until gates.GATE_PARK_AFTER failures park it for an operator.
GATE_EVAL_ATTEMPTS = 3
# TB2 verification (validator/side_tournament/gates.py, bot defaults): the node that ran a model's TB2 is checked by running
# TB2_VERIFY_TASKS of its tasks, drawn at random after its runs came back, TB2_VERIFY_RUNS times on a second, independently
# rented node (one wave at 6 trials per GPU on 4 GPUs: 8 x 3 = 24 trials). The mean paired difference of the per-task
# resolved rates must be within max(TB2_VERIFY_MIN_TOLERANCE, TB2_VERIFY_Z x its standard error), else the model's TB2 is
# held for a person. Loose on purpose (TB2 trials are noisy): it catches a node that reports made-up rewards, not a small
# shading.
TB2_VERIFY_TASKS = 8
TB2_VERIFY_RUNS = 3
TB2_VERIFY_Z = 3.29
TB2_VERIFY_MIN_TOLERANCE = 0.15

# --- The crown benchmark runner (validator/side_tournament/lium.py, ops/tools/benchmarks/cascade_runner.py) -------------
# Product owner, 2027-01-01: "use lium, it's cheaper for the benchmarks". "lium": the crown benchmarks are generated on a
# secure Lium node the validator rents (lium.crown_benchmarks_step), graded by the validator and checked against a Runpod
# re-run of a random slice. "runpod": the GRPO eval path (gates.run_round_gates), as the regression gates run.
CROWN_RUNNER = "lium"
# Samples generated per item on the crown runner (product owner, 2027-01-01; maths, beyond_aime and lcb WanderingWeights,
# 2027-01-02: the settings of our comparison run against Affine's published table, C68). An item's score is the mean over
# them.
CROWN_SAMPLES_PER_ITEM = {
    "maths": 8,  # AIME 2026, HMMT Feb 2026, HMMT Nov 2025 (avg@8)
    "beyond_aime": 8,
    "lcb": 4,
    "ifeval": 4,
    "mmlu_pro": 4,
    "ifbench": 4,
}
# A crown benchmark's decoding where it is not the GRPO eval path's (validator/evaluation/grpo_generation.
# generation_settings: temperature 1.0, top-p 0.95, top-k 20, 32,768 new tokens, thinking on), WanderingWeights
# 2027-01-02 (C68's settings). Only these fields may differ (cascade_runner.DECODING_FIELDS). The Runpod slice re-run of the
# anti-fake check (lium.runpod_slice_scores) uses the same decoding and samples per item as the box.
CROWN_DECODING: dict[str, dict[str, float | int]] = {
    "maths": {"max_new_tokens": 65_536},
    "beyond_aime": {"max_new_tokens": 65_536},
    "lcb": {"temperature": 0.6, "max_new_tokens": 81_920},
}
# Bot estimate of the box's generation, for the final's time budget alert only (driver.final_stage_hours): the crown
# runner has no time limit (WanderingWeights 2027-01-01: a benchmark is never stopped before it is done).
CROWN_GENERATION_ESTIMATE_S = 6 * 60 * 60
# The anti-fake check (lium.slice_agrees). Bot defaults: this many items per benchmark, drawn at random by the
# validator and never told to the box, are re-run per model on Runpod (with the box's samples per item and decoding). Per
# model, the paired per-item difference (box - Runpod) must have a mean within max(CROWN_VERIFY_MIN_TOLERANCE, z x its
# standard error), pooled over every slice item (z = CROWN_VERIFY_Z, two-sided 99%) and on each benchmark's slice alone
# (z = CROWN_VERIFY_BENCHMARK_Z, two-sided 99.9%); any miss holds the Lium result (the final waits for a person). An honest
# box trips one of the six tests about 1.5% of the time per model (normal approximation).
CROWN_VERIFY_ITEMS = 24
CROWN_VERIFY_Z = 2.576
CROWN_VERIFY_BENCHMARK_Z = 3.29
CROWN_VERIFY_MIN_TOLERANCE = 0.03

# Item pools. Dataset ids are constants; nothing downloads at import time. None are verified from this box (no network).
TB2_DATASET = "laude-institute/terminal-bench-2"  # tasks live in a git repo; the loader expects a list of task ids
LCB_DATASET = "livecodebench/code_generation_lite"
LCB_RELEASE = "release_latest"  # D6 default: newest release window
# The repo's loader script (code_generation_lite.py) is never run: lcb.load_items reads its jsonl files at this revision.
# Pinned 2027-01-01 to the head of main (HF dataset API, last modified 2025-06-05), the revision the committed benchmark
# hash file was built from. LCB_RELEASE_FILES is the script's ALLOWED_FILES entry of each release at this revision
# (release_latest = release_v6 = test.jsonl .. test6.jsonl). A new LCB release means a new revision, files and hash file.
LCB_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LCB_RELEASE_FILES = {
    "release_v5": ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl"),
    "release_v6": ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"),
    "release_latest": ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"),
}
LCB_MIN_CONTEST_DATE = "2025-02-01"  # D6 default: only problems released after this date (contamination window)
# The crown's maths benchmark (WanderingWeights, 2027-01-02: the newest contests, pooled for statistical power): one pool of
# (id prefix, dataset, split, revision). Verified 2027-01-02 (HF): each one split "train", columns problem_idx (int), answer
# and problem (HMMT Feb 2026 also problem_type); AIME answers are integers, HMMT answers LaTeX expressions (math-verify
# grades them). No id column: an item's id is its prefix and row index, so each revision (the row order) is pinned.
MATHS_SOURCES = (
    ("aime26", "MathArena/aime_2026", "train", "d61f486805306e6e6b5913504c07763a99e1b112"),  # 30 problems
    ("hmmtf26", "MathArena/hmmt_feb_2026", "train", "589a53fe152febc0f4f99f3e561007bf8da8e664"),  # 33 problems
    ("hmmtn25", "MathArena/hmmt_nov_2025", "train", "118dbfb45c4c9467c672268ed55166642897aa46"),  # 30 problems
)
# Verified 2027-01-01 (HF dataset API and datasets-server): one split "test", 100 rows, columns problem (string) and answer
# (int64), no id column: an item's id is its row index, so the revision (the row order) is pinned.
BEYOND_AIME_DATASET = "ByteDance-Seed/BeyondAIME"
BEYOND_AIME_SPLIT = "test"
BEYOND_AIME_REVISION = "c705198ae1043810b1e1693bd879250b51a7a523"
IFEVAL_DATASET = "google/IFEval"  # D6 default
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"  # pinned 2027-01-02, the head of main
# The IF gate's source (DG4: IFEval; IFBench is the crown's own benchmark).
IF_GATE_DATASET = IFEVAL_DATASET
# The crown's IFBench (verified 2027-01-01, HF dataset API): the IFBench test set, 300 prompts in one parquet file whose
# split is named "train" (data/train-00000-of-00001.parquet, sha256 80037e4d99c39a55...), columns key, prompt,
# instruction_id_list, kwargs. ODC-BY-1.0. Pinned by revision.
IFBENCH_DATASET = "allenai/IFBench_test"
IFBENCH_SPLIT = "train"
IFBENCH_REVISION = "ed7c12452594b7028b15807b86d3938150b663ae"
MMLU_PRO_DATASET = "TIGER-Lab/MMLU-Pro"  # test split: 12,032 questions, fields question_id, question, options, answer
MMLU_PRO_SPLIT = "test"
MMLU_PRO_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"  # pinned 2027-01-02, the head of main

# Generation.
MATHS_TEMPERATURE = 0.6
MATHS_MAX_TOKENS = 16_384
LCB_MAX_TOKENS = 8_192
IFEVAL_MAX_TOKENS = 2_048
MMLU_PRO_MAX_TOKENS = 4_096
LCB_TEST_TIMEOUT_S = 6.0
TB2_CONCURRENCY = 4

# --- The TB2 box runner (tb2_box.py, build plan C8). Values from the team's TB2 runs (conclusions C62, C67). -------------
# Agent wall-clock cap per trial. 900 s is the 15-min limit of C67 (the published table's limit).
TB2_AGENT_TIMEOUT_S = 900
# Concurrent trials per GPU of the box. The limit is wall-clock, so a score depends on decode speed: keep this fixed, never
# share the box's GPUs between two models, and only compare vectors from the same GPU type (the runner records it).
TB2_TASKS_PER_GPU = 6
# Above this many concurrent trials Docker runs out of bridge subnets unless daemon.json sets default-address-pools.
TB2_DOCKER_POOLS_CONCURRENCY = 32
# A gate needs at least this share of its tasks scored for both models (infra failures are rerun once, then left out).
TB2_MIN_SCORED_FRACTION = 0.8
GENERATION_CONCURRENCY = 16
