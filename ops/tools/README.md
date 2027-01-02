# Ops tools

Python and shell tools for operators, grouped by domain. Run Python tools from the repository root as modules, for example `python -m ops.tools.god_monitor`.

## Contents

| Path | Purpose |
| --- | --- |
| `benchmarks/` | The Cascade crown benchmarks (IFEval, AIME, BeyondAIME, LiveCodeBench, MMLU-Pro, Terminal-Bench 2, IFBench) and GPQA (round 1's MCQ term source): loaders, scorers, the public crown runner and an ops gate harness. |
| `config/` | Interactive env-file generation. |
| `datasets/` | Dataset generation tools. |
| `db/` | SQL snippets for inspecting task state. |
| `evaluation/` | Manual evaluation and reward function tools. |
| `god_monitor/` | Read-only tournament monitoring CLI with an interactive menu. |
| `incoming_changes/` | Validates `docs/incoming_changes.yaml` and marks entries shipped. |
| `observability/` | Log shipping smoke test. |
| `quant/` | Freeform publication tools (`reconcile_freeform_publications.py`, `verify_freeform_release.py`) and `chat_label_parity.py`. |
| `scoring/` | Scoring and weight calculation inspection. |
| `side_tournament/` | Cascade tools: `check_answers` (miners check their answers files), the question set builders (`build_checkable_if` rebuilds the IF set's maths-prompt questions with a reference answer and answer-item rules from `answer_item_rules`, drops base prompts overlapping the maths set, writes a new `pool.jsonl` and manifest; `benchmark_hashes --add gpqa` adds GPQA to the n-gram hash file), `merge_stage_pool` (merges a stage's old `train.jsonl` and `test.jsonl` into its one `pool.jsonl` with a new manifest, streamed; prints the manifest sha256 to pin in `stages.py`), `rule_cost_calibration` (the rule-cost calibration of round 1's answer-item rules on one model, the start model by default: `build` writes the 450 MCQ items and 150 checkable IF questions each ruled and plain and a `cascade_runner` job, the job runs on a GPU box, `grade` grades every sample with `answer_rules_reward` and prints the overall, per-part and per-rule rule cost against the bars (overall at most 0.03, a core rule above 0.05 flagged); information only, it changes nothing; steps in its docstring), `stage_rule_calibration` (the same for the maths and code stages' format rules: `build --stage maths|code` writes 200 questions of the stage's pool each plain and ruled and a `cascade_runner` job with the stage's system prompt, `grade` grades with the stage grader and `math_rules_reward` / `code_rules_reward` and prints the answer rate each way, unread answers, tokens and (code) grading time per sample, and per rule its held rate and cost against the bars; information only), `recompute_pool_draw` (anyone recomputes a completed tournament's pool draw from its published seeds and the stage files the public API serves once it is completed; `--stage-rules` also prints each maths and code split's ruled ids and records_hash), `crown_hold` (an operator awards or denies a held crown), `final_operator` (an operator shows a final, retries its parked benchmarks (`retry`, `--tb2` to run TB2 again; clears the Lium failed-node lists, keeps held nodes out and moves held crown results aside), lists and drops running shard rows no live deployment backs (`shards`, `release-shards`), re-measures or drops a player whose score terms are held on any round (`terms-show`, `terms-retry`, `terms-drop --round N`), or concludes or fails a final that cannot finish: writes the verdict; the tournament is then completed by the usual sign-off, `tb request tournament-complete`; refused while a benchmark run of the final is live; reads `DATABASE_URL` and `LIUM_API_KEY` from `.vali.env`), and review and scan tools. |
| `simulations/` | Scoring and training-hours simulations. |
| `tasks/` | Task preparation probe. |
| `tournament/` | Tournament control and inspection tools. |
| `trainer/` | Trainer smoke test. |

## Freeform publication tools

`quant/reconcile_freeform_publications.py` inspects and re-runs the two public freeform publications: the champion's decoder release and the boss-round decoded model repos. The validator runs the same reconcile in the background. It needs the validator's `.vali.env`.

```bash
python -m ops.tools.quant.reconcile_freeform_publications                  # report only
python -m ops.tools.quant.reconcile_freeform_publications --apply          # reconcile and wait
python -m ops.tools.quant.reconcile_freeform_publications --release --tournament-id T --hotkey H [--allow-boss]
python -m ops.tools.quant.reconcile_freeform_publications --publish-decoded --tournament-id T
```

| Flag | Effect |
| --- | --- |
| none | Prints what a reconcile would publish. Writes nothing. |
| `--apply` | Runs the reconcile. |
| `--release` | Releases one decoder snapshot. `--allow-boss` admits the burn hotkey. |
| `--publish-decoded` | Publishes one tournament's boss-round decoded models. |
| `--json` | Machine-readable output. |

> [!IMPORTANT]
> `--apply`, `--release` and `--publish-decoded` write to public Hugging Face repositories. The tool takes no cross-process lock, so avoid running it while the validator is publishing the same item.

`quant/verify_freeform_release.py` verifies a released freeform result from public inputs only: the scorecard, the released decoder snapshot, the released repository and the artifact.

## See also

- [Freeform publications](../../validator/tournament/README.md#freeform-publications): what is published and when.
- [Evaluations and manual tools](../../docs/developer.md#evaluations-and-manual-tools): manual evaluation commands.

`quant/chat_label_parity.py` checks compression chat labels against the text eval's own axolotl labelling, row by row. Run it where axolotl is installed (the text evaluator image), from the repo root. It reads raw chat rows (JSONL, dataset columns) and a tokenizer from Hugging Face, writes nothing, prints the number of identical rows and the first mismatches, and exits 1 on any mismatch.

```bash
python -m ops.tools.quant.chat_label_parity --rows rows.jsonl --tokenizer Qwen/Qwen3-8B-Base [--chat-template tokenizer_default]
```
