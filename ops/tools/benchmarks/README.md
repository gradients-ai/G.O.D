# Benchmark gates (affine-answers final)

`gates.run_benchmark_gates(challenger_repo, boss_repo, config) -> GateResults` runs TB2, LiveCodeBench, maths and IFEval for both models on the same seeded item draw. Per benchmark it records the paired 99% bootstrap lower bound of mean(challenger - boss) per-item score next to its margin (`validator.side_tournament.advance.accuracy_gap_lower_bound`); `per_benchmark[name]` holds `lower_bound, margin, n_items, passed, seed, items_sha256, challenger_mean, boss_mean`. `GateResults.passed` is `gates.uplift_rule` (D6): the average uplift (challenger_mean - boss_mean) over the enabled benchmarks is above 0, at most one benchmark regresses, and by no more than its allowance (`constants.BENCHMARK_ALLOWANCES`). A benchmark that cannot run (no loader, no runner, generation error) fails closed with an `error` entry. The final (`validator/side_tournament/final.py`) applies `uplift_rule` to the per-benchmark scores; the pod that will run the gates for it (D6b) is not built.

Constants (sizes, margins, allowances, dataset ids) are in `constants.py`. The TB2 allowance is derived from published run-to-run noise; the other three are placeholders marked `# measure`. The seed is `config.seed`; rotate it per final and it is derived per benchmark and recorded.

| Module | Item | Scorer |
| --- | --- | --- |
| `maths.py` | AIME-style problem, 16 samples | repo's `math_boxed_answer_reward` (math-verify), mean over samples |
| `lcb.py` | stdin-style LiveCodeBench problem | last python block run by the code stage's reward (`validator/tasks/rewards/code_tests.py`): `python -I`, empty environment, time, memory and output limits, no network where `unshare` works |
| `ifeval.py` | IFEval prompt | the IF stage's checks (`validator/tasks/rewards/if_checks.py`, without its content check) for 24 of IFEval's 25 instruction ids (not `language:response_language`); items with other ids or unusable kwargs are dropped for both models. Not the official scorer; not comparable with published numbers |
| `tb2.py` | Terminal-Bench 2 task, 5 runs | resolved rate over runs, via an injectable `TB2Runner` |

`gates.aa_noise(...)` simulates two identical models and reports the lower-bound spread and false-fail rate, to size the margins.

## What runs where
- Anywhere (tested): scorers, gate math, selection, orchestration with a mock client, the OpenAI-compatible client against a mock transport.
- Needs a GPU box: serving both models (vLLM, `OpenAICompatClient({repo: base_url})`).
- Needs a rented box with Docker + network: TB2 (implement `TB2Runner.run_task`). LCB programs get network, pid and user namespaces from `unshare` where it works; set `SIDE_CODE_REQUIRE_ISOLATION=1` to refuse to grade without them. They can still read world-readable files.

## Stubbed or unverified
- No real `TB2Runner` exists. Dataset ids and column names (`constants.py`) were not checked against the hub; loaders import `datasets` lazily and are untested.
- LCB uses public tests only and drops functional-signature problems. IFBench (preferred in D6) is not implemented.
- Loaders return the whole pool; the caller wires them into `BenchmarkConfig.loaders`.
- A/A noise has only been simulated, not measured on real models.
