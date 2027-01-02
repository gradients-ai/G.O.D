# Benchmark gates (Cascade final)

`gates.run_benchmark_gates(challenger_repo, boss_repo, config) -> GateResults` runs TB2, LiveCodeBench, maths and IFEval for both models on the same seeded item draw. Per benchmark it records the paired 99% bootstrap lower bound of mean(challenger - boss) per-item score next to its margin (`validator.side_tournament.advance.accuracy_gap_lower_bound`); `per_benchmark[name]` holds `lower_bound, margin, n_items, passed, seed, items_sha256, challenger_mean, boss_mean`. `GateResults.passed` is `gates.uplift_rule` (D6): the average uplift (challenger_mean - boss_mean) over the enabled benchmarks is above 0, at most one benchmark regresses, and by no more than its allowance (`constants.BENCHMARK_ALLOWANCES`). A benchmark that cannot run (no loader, no runner, generation error) fails closed with an `error` entry. This harness is for ops runs. The side tournament does not use `run_benchmark_gates`: its gates and crown run on the GRPO eval path (`validator/side_tournament/gates.py`) with these modules' loaders, and the final decides the crown with the main tournaments' rule (`gates.crown_rule`), not `uplift_rule`.

Constants (sizes, margins, allowances, dataset ids) are in `constants.py`. The TB2 allowance is derived from published run-to-run noise; the other three are placeholders marked `# measure`. The seed is `config.seed`; rotate it per final and it is derived per benchmark and recorded.

| Module | Item | Scorer |
| --- | --- | --- |
| `maths.py` | AIME-style problem, 16 samples in this harness (`load_maths_items`: the crown's maths pool, AIME 2026 + HMMT Feb 2026 + HMMT Nov 2025, 93 problems at pinned revisions (`constants.MATHS_SOURCES`), keyed `<source>:<row index>`; `load_beyond_aime_items`: BeyondAIME, 100 problems at a pinned revision, keyed by row index) | repo's `math_boxed_answer_reward` (math-verify), mean over samples |
| `lcb.py` | stdin-style LiveCodeBench problem (`livecodebench/code_generation_lite` jsonl files read at a pinned revision, `constants.LCB_REVISION`; the repo's loader script is never run) | last python block run by the code stage's reward (`validator/tasks/rewards/code_tests.py`): `python -I`, empty environment, time, memory and output limits, no network where `unshare` works |
| `ifeval.py` | IFEval prompt (`google/IFEval` at a pinned revision, `constants.IFEVAL_REVISION`) | the IF stage's checks (`validator/tasks/rewards/if_checks.py`, without its content check) for 24 of IFEval's 25 instruction ids (not `language:response_language`); items with other ids or unusable kwargs are dropped for both models. Not the official scorer; not comparable with published numbers |
| `mmlu_pro.py` | MMLU-Pro question (`TIGER-Lab/MMLU-Pro` test split at a pinned revision, `constants.MMLU_PRO_REVISION`) | `mmlu_pro_reward`: the option letter picked after the last `</think>` against the gold letter, mean over samples |
| `gpqa.py` | GPQA question (`Idavidrein/gpqa` `gpqa_extended.csv`, gated: read from a local copy pinned by sha256, env `SIDE_GPQA_PATH`, never downloaded at runtime; one of round 1's MCQ term's two harder sources, `constants.MCQ_TERM_HARD_SOURCE`, not a crown benchmark) | graded by the MCQ term's `answer_rules_reward` |
| `supergpqa.py` | SuperGPQA question (`m-a-p/SuperGPQA` `SuperGPQA-all.jsonl` at a pinned revision, ODC-BY: read from a local copy pinned by sha256, env `SIDE_SUPERGPQA_PATH`, never downloaded at runtime; the MCQ term draws its `hard` items only, never one whose question text is an MMLU-Pro question's; the default harder source, not a crown benchmark) | the MMLU-Pro prompt, graded by the MCQ term's `answer_rules_reward` |
| `ifbench.py` | IFBench prompt (`allenai/IFBench_test` at a pinned revision, the crown's 7th benchmark) | `validator/tasks/rewards/ifbench_checks.py`, a stdlib port of IFBench's verifiers, for 57 of its 58 test instruction ids (not `words:start_verb`, which needs a POS tagger); items with other ids or unusable kwargs are dropped for both models (294 of 300 kept). Not the official scorer; not comparable with published numbers |
| `tb2.py` | Terminal-Bench 2 task, 5 runs | resolved rate over runs, via an injectable `TB2Runner` |
| `tb2_box.py` | the runner: TB2 on a rented GPU box | `TB2BoxRunner(box, suite_url=...)`, see below |
| `cascade_runner.py` | the crown runner, public, no secrets: vLLM generation only, for a `CrownJob` file (per benchmark its samples per item and decoding, `constants.CROWN_SAMPLES_PER_ITEM` and `CROWN_DECODING`) | hash-checks every weight file against the job, writes raw generations to `results.json`; the validator grades (`validator/side_tournament/lium.py`) |

`gates.aa_noise(...)` simulates two identical models and reports the lower-bound spread and false-fail rate, to size the margins.

## What runs where
- Anywhere (tested): scorers, gate math, selection, orchestration with a mock client, the OpenAI-compatible client against a mock transport.
- Needs a GPU box: serving both models (vLLM, `OpenAICompatClient({repo: base_url})`).
- Needs a rented box with Docker + network: TB2, through `tb2_box.TB2BoxRunner`. LCB programs get network, pid and user namespaces from `unshare` where it works; set `SIDE_CODE_REQUIRE_ISOLATION=1` to refuse to grade unless programs have no network. The side tournament's LCB gate grades through the code grader instead ([code tasks](../../../validator/evaluation/README.md#code-tasks)). They can still read world-readable files.

## Stubbed or unverified
- `tb2_box.py` has only run against a fake box; its first real run is the one TB2 task of test run T-CASCADE. Dataset ids, revisions and column names (`constants.py`) were checked against the hub for the maths sources, IFEval and MMLU-Pro (2027-01-02), and BeyondAIME and IFBench (2027-01-01); loaders import `datasets` (4.x) lazily and are untested.
- LCB uses public tests only and drops functional-signature problems. The crown's 7th benchmark is IFBench (`CROWN_SEVENTH_BENCHMARK`).
- Loaders return the whole pool; the caller wires them into `BenchmarkConfig.loaders`.
- A/A noise has only been simulated, not measured on real models.

## TB2 box runner (`tb2_box.py`)

The team's TB2 tooling of conclusions C62/C67 driven from Python, not a new harness: Harbor 0.31.0 runs the
terminal-bench-2-1 tasks (89, from the team bucket tarball `experiments/tb2-daniel-grpo-model/terminal-bench-2-1.tgz`,
sha256 checked) with the Qwen Code agent 0.30.6, and vLLM 0.35.0 serves the model on the same box (qwen3 tool-call and
reasoning parsers, 128k context, all GPUs data parallel), reached by the task containers at `http://172.17.0.1:8000/v1`.

- `TB2BoxRunner(box, suite_url=<presigned URL of the tarball>, hf_token=None)`. `box` is any object with
  `async run(command, *, timeout_s, env) -> BoxResult` (bash as root on the box); secrets go in `env` only.
- `evaluate(repo, revision, task_ids, runs)`: setup once (pinned installs, network check of the agent's downloads, Docker
  Hub, task files, disk prune loop), serve `repo@revision` (tool-call smoke test), run the runs as concurrent Harbor jobs
  (`TB2_TASKS_PER_GPU` trials per GPU in total, agent cap `TB2_AGENT_TIMEOUT_S` patched into the printed config and
  checked), rerun infra failures once, check the server is still alive, and return per run and task 1.0 / 0.0 / None.
  Jobs are started with nohup and have deterministic names: a dropped connection or a restarted runner collects them.
  There is no time limit on a job: it is waited for (`wait_for_background`) until its process exits, and counts as dead
  only when its process is gone without an exit code or the box is unreachable for `BOX_UNREACHABLE_S` (30 min) in a
  row. The agent cap per trial and the served context are the benchmark's rules; `SETUP_TIMEOUT_S` and
  `SERVE_TIMEOUT_S` only bound getting the box ready. Serving the model already served (a re-attached runner) leaves the
  server running.
- Scoring: pass is reward 1 (recomputed from the trials, not Harbor's mean); a trial whose model never ran (no reward, no
  output tokens) is infra: rerun once, then None. The qemu tasks are not in the pool (`load_pool`: 87 tasks).
- Refuses a box with more than `TB2_DOCKER_POOLS_CONCURRENCY` concurrent trials unless `/etc/docker/daemon.json` sets
  `default-address-pools`. `run_task` implements `TB2Runner` for `tb2.run`; `close()` stops the server, not the box.
- The side tournament's final uses it through `validator.side_tournament.gates.tb2_runner` (`GATE_TB2_ENABLED`, on): `TB2_RUNNER` when set, else `lium.LiumTB2Runner`, one Lium rental per model with no token and the tarball from the plain public URL `CASCADE_TB2_SUITE_URL`. Neither: TB2 fails closed and there is no crown.
