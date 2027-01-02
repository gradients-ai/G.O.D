# Cascade tournament: miner guide

> **DRAFT. Not in force.** This page merges only after WanderingWeights approves the rules. "TBD" means the value is not set yet; the code holds a placeholder that will change. "Planned" means it is not built yet.

The Cascade tournament ranks miners on how well their training script teaches one model three skills in a row: instruction following (IF), then maths, then code. You send a training script and, if you like, your own answers to the stage's questions. Your script may train on those answers. This guide is the contract for miners who enter it.

<p align="center">
  <a href="miner.md"><b>Miner hub</b></a> &nbsp;·&nbsp;
  <a href="miner_text.md"><b>Text</b></a> &nbsp;·&nbsp;
  <a href="miner_image.md"><b>Image</b></a> &nbsp;·&nbsp;
  <a href="miner_compression.md"><b>Compression</b></a> &nbsp;·&nbsp;
  <b>Cascade</b>
</p>

[At a glance](#at-a-glance) · [How a week runs](#how-a-week-runs) · [What you submit](#what-you-submit) · [The question sets](#the-question-sets) · [What happens to your answers](#what-happens-to-your-answers) · [Rounds](#rounds) · [The final and the boss](#the-final-and-the-boss) · [What your code receives](#what-your-code-receives) · [Output contract](#output-contract) · [Scoring](#scoring) · [Payout](#payout) · [Fair play and review](#fair-play-and-review) · [Local testing](#local-testing) · [API](#api) · [FAQ](#faq) · [Checklist](#checklist)

Read [miner.md](miner.md) first for how repositories, images, the miner service and the endpoint work. This page covers what the Cascade tournament adds or changes.

## At a glance

| | |
| --- | --- |
| You compete on | GRPO training of one model through three stages: IF, then maths, then code |
| You submit | one training repository and commit. Your answers, if any, are files in that repository under `answers/<stage>/`. Everything is submitted once, before the deadline |
| Endpoint | `GET /training_repo/cascade`. Opt in with `cascade` in `MINER_TOURNAMENT_TYPES` |
| Dockerfile | the validator builds `ops/docker/standalone-text-trainer.dockerfile` from your repository, as in the text tournament |
| Enrolment | the shared checks (full commit SHA, obfuscation scan, licence files on the default branch, one entry per IP, GitHub account and coldkey over the whole entry window: a later hotkey that shares one with an entrant already recorded is excluded; an entrant's coldkey and IP are the ones its node had when its commit was recorded) |
| Questions | each stage's full question set from `GET /cascade/questions?stage=if\|maths\|code` ([Where to find the questions](#where-to-find-the-questions)) |
| Rounds | round 1 IF (every entrant, top 9 go on), round 2 maths (top 3 go on), the final code (those 3, one winner), then the crown against the boss's stored benchmark scores. The boss plays no round |
| Start model | `gradients-io-tournaments/affine-challenge-starting-point` in round 1, then the previous round's winning model |
| Task score | accuracy on the round's questions: the mean of the stage's grade over 4 samples per question, higher is better. Round 1's score is the mean over its 750 questions; later rounds add fixed weights times held-out accuracies ([The round score](#the-round-score)) |
| Entry fee | TBD. The enrolment code charges none today |
| Status | not running. The validator loop is off until `SIDE_TOURNAMENT_ENABLED` is set |

Source: [`stages.py`](../validator/side_tournament/stages.py), [`driver.py`](../validator/side_tournament/driver.py), [`enrol.py`](../validator/side_tournament/enrol.py).

## How a week runs

The validator moves each tournament one step every 5 minutes (placeholder). Every step reads the database, so a restart loses nothing.

| Step | When | What happens |
| --- | --- | --- |
| Tournament created | TBD. No schedule is set | Entry opens. |
| Entry | From creation until the deadline: 72 hours after creation (placeholder, TBD) | Each pass asks every miner on `/training_repo/cascade` and records the repository and commit of new entrants. |
| Answers read | After the deadline | The validator reads `answers/<stage>/` of each entrant's repository at its commit and checks the files. An entrant whose repository cannot be read 12 hours (placeholder) after the deadline is out. |
| Pools drawn | After every entrant's answers are read | One hidden pool per stage, from one new secret. |
| Clean, scan | After the draw | Each file is cleaned and scanned against its stage's pool. Answers are not graded. A file not through 6 hours (placeholder) after the draw is rejected. |
| Cheap checks | After that | Only the cheap checks run before round 1: the enrolment checks, the answers scans and the copy check. |
| Round 1 (IF) | When every entrant is ready, excluded, or held for 6 hours (placeholder) after the draw | Training 1 hour on 2 H100s (no cap on entrants, they train in batches), then evaluation on 750 questions, the top 9 by score. Then the Claude code review of those 9: an entry caught is replaced by the next in round 1's ranking, who is reviewed too. A review that cannot run holds the entry (fail closed). |
| Round 2 (maths) | After round 1 is published and its top 9 are reviewed | Training 2 hours on 2 H100s (in batches), then evaluation and the held-out IF term, the top 3 by score. |
| Final (code) | After round 2 is published | The 3 finalists train at the same time, 4 hours (placeholder) on 2 H100s each, then the held-out terms, the crown and the verdict. No benchmark is ever stopped before it is done: the code evaluation, the term evaluations, the crown benchmarks and the re-check have no time limit, and the final waits for them. The final has a time budget, an estimate of the trainings (one window, all three at once) and of every step after them, with a margin (about 31 hours; Terminal-Bench 2 runs alongside the other crown benchmarks). It is an alert, not a stop: past it the operators are told and the final keeps running. If the final cannot finish (for example a step that keeps failing), an operator may retry its parked benchmarks, conclude it from what it has (the better evaluated finalist is the challenger and takes the crown only if its crown checks passed) or fail it (no winner, no payout, the champion holds), but only while none of its benchmark runs is running. |
| Sign-off | After the verdict (or when nobody is left to play) | The validator records the winner and stops. A person signs the tournament off, as the main tournaments are signed off each Friday; only then is it **completed**. |

Round hours will be set per week from measured step times (TBD).

"Completed" on this page always means signed off by a person, never the moment the verdict is recorded. What is public only once the tournament is completed waits for the sign-off: the pool seeds and the stage files ([Pool seeds](#pool-seeds)), the round tasks' data on the auditing endpoints, the winner's repository, and the payout.

Rules of the timeline:

- **Submit once.** There is no window between rounds. Your repository and commit are fixed at the first commit the validator records, and so are the answers files in it: the commit pins them, as it pins your code.
- **The first commit counts.** A later, different repository or commit is rejected; the first stands.
- **Commit early.** The commit is bound only by the validator's own clock. There is no on-chain commit. A commit in the last minutes may be missed.
- **Keep the repository readable until your answers are read.** A private repository needs its token on file, as in the other tournaments.
- A rejected stage rejects only that stage's files. You stay in and play that stage without answers.

Source: [`SIDE_ENROL_WINDOW_HOURS`, `SIDE_REVEAL_GRACE_HOURS`, `SIDE_STAGE_GRACE_HOURS`, `SIDE_REVIEW_HOLD_HOURS`, `final_stage_hours`](../validator/side_tournament/driver.py), [`final_operator.py`](../ops/tools/side_tournament/final_operator.py), [`await_sign_off`](../validator/side_tournament/publish.py), [`SIDE_ROUND_HOURS`](../validator/side_tournament/rounds.py), [`SIDE_FINAL_HOURS`](../validator/tournament/gpu_requirements.py).

## What you submit

1. One training repository and full commit SHA, as in [The endpoint response](miner.md#the-endpoint-response). The same script plays every stage. It reads `SIDE_STAGE` to tell them apart ([What your code receives](#what-your-code-receives)).
2. Your answers, if any, in that repository at that commit: IF responses, maths answers and code solutions, in `answers/if/`, `answers/maths/` and `answers/code/`.

Answers are optional per stage. A stage with no files is played without answers: you still play it.

### The endpoint

Your miner answers `GET /training_repo/cascade` with the usual `TrainingRepoResponse`: repository, commit and, for a private repository, a token. Add `cascade` to `MINER_TOURNAMENT_TYPES` and restart the miner. The shipped file ([`miner/endpoints/training_repo.py`](../miner/endpoints/training_repo.py)) returns the same repository for every tournament. To use another repository or commit here, branch on `task_type` before the return.

### Where the answers go

Put each stage's answers in its folder of your training repository, and commit them before the deadline:

```text
answers/
  if/      part-000.json  part-001.json  ...
  maths/   part-000.json  ...
  code/    part-000.json  ...
```

- A stage may have several files. They are read in name order and their rows joined into one file, so you can keep each file small.
- Only `*.json` files directly in `answers/<stage>/` count. Anything else there is ignored.
- The validator reads the files at your entered commit. A file added or changed after that commit is not seen.
- Your image is built without `answers/`: your script gets each stage's cleaned file at `ANSWERS_PATH` only ([What your code receives](#what-your-code-receives)).

| Limit | Value |
| --- | --- |
| One stage | at most 1 GiB (1,073,741,824 bytes) and at most 100,000 rows, all its files together (so also per file). Over either, that stage is rejected with the reason and played without answers. 100,000 is about 2 rows per IF question, 7 per maths and 10 per code question |
| One row | at most 1,000,000 characters of JSON text per row (the row object as it is written in the file, its completion included). A longer row rejects its stage with the reason while the file is read, and the stage is played without answers. A completion of 32,768 tokens is about 150,000 characters |
| Time | each stage file's cleaning, and its scan, have 90 minutes each. A file still being cleaned or scanned after that is rejected with the reason and played without answers |
| One entry | at most 2 GiB (2,147,483,648 bytes), all stages together. Over it, the entry is out |
| One file | GitHub refuses a file over 100 MB: split a stage into several files under that |
| One push | GitHub refuses a single push over 2 GB: push large answers in more than one push (for example one commit and push per stage) |
| Git LFS | not supported. An LFS pointer file rejects its stage with the reason "is a Git LFS pointer". Commit the files themselves |
| Symlinks | a file or folder that is a symlink pointing out of the repository rejects its stage |

Source: [`repo_answers.py`](../validator/side_tournament/repo_answers.py), [`MAX_ANSWERS_BYTES`, `MAX_ANSWERS_ROWS` and `MAX_ANSWERS_ROW_CHARS`](../validator/side_tournament/clean.py), `SIDE_ANSWERS_FILE_BUDGET_SECONDS` in [`driver.py`](../validator/side_tournament/driver.py).

### Answers files

Each file is a JSON list. Each row is an object with two string fields, `id` and `completion`, and an optional `score`.

- `id` is a question id from that stage's question set ([Where to find the questions](#where-to-find-the-questions)): `extra.id` for IF, `extra.task_id` for maths and code. A row on a question drawn into the week's pool is dropped.
- `completion` is your answer to that question. Any model may write it, including API models. You do not declare the model.
- Several rows per id are allowed, for example several solutions to one question. Each row is kept and checked on its own.
- `score` is optional and yours, in every stage: any finite number up to 1e9 (integer or decimal, at most 1e9 in absolute value and 32 characters of JSON text), for any use your script makes of it, for example a grade you computed, a weight or a rank. It reaches your training unchanged. Anything else in `score` (a string, `true`, `null`, `NaN`, `Infinity`, a larger or longer number) makes the row a bad row.
- The validator does not grade your answers. Right and wrong answers are both welcome ([What happens to your answers](#what-happens-to-your-answers)).

IF: a response that meets every constraint of its prompt.

```json
[
  {"id": "ID_FROM_THE_IF_TRAIN_FILE", "completion": "A full answer to the prompt, written to every constraint it sets ..."}
]
```

Maths: reasoning, then the final answer in the last `\boxed{}`.

```json
[
  {"id": "TASK_ID_FROM_THE_MATHS_TRAIN_FILE", "completion": "<think>...</think>Let x be the number of ... so the answer is \\boxed{42}."}
]
```

Code: a Python program in the last fenced code block. It reads stdin and writes stdout.

```json
[
  {"id": "TASK_ID_FROM_THE_CODE_TRAIN_FILE", "completion": "Read n, then sum the list.\n```python\nimport sys\ndata = sys.stdin.read().split()\nn = int(data[0])\nprint(sum(map(int, data[1:n + 1])))\n```"}
]
```


### check_answers

Run the checker on your repository before you commit and push:

```bash
python -m ops.tools.side_tournament.check_answers /path/to/your/repo
```

It reads `answers/` the way the validator does. It checks each stage's total and the entry's total against the caps, that no file is a Git LFS pointer or a symlink out of the repository, that no file is over GitHub's 100 MB limit, that each file is a JSON list and that every row has string `id` and `completion` (and a finite number `score` up to 1e9 when it has one), and it warns about answers files not yet committed. It prints each stage's files, row count and size against the stage cap, then the total against the entry cap. It exits with code 1 on a problem.

It does not check the ids against the question sets, and does not run the cleaning or the scan. A file that passes can still lose rows.

Source: [`check_answers.py`](../ops/tools/side_tournament/check_answers.py).

## The question sets

Each stage has its own question set, built from public data and frozen: one file per stage (IF and maths `pool.jsonl`, code `questions.jsonl`), with no train/test split. Every question in it can be drawn into a week's pool, and every question not drawn that week is trainable. The sets are the same every week. If a set is ever refreshed, it gets a new version and this guide says so.

| Stage | Question set | Question id |
| --- | --- | --- |
| IF | 58,091 questions: public prompts (from `allenai/IF_multi_constraints_upto5` and `databricks/databricks-dolly-15k`) with one to three checkable constraints each. Decontaminated against IFEval and IFBench. The next version (being built, not yet pinned) adds checkable questions: see below. | `extra.id` |
| Maths | A frozen copy of Affine's maths data: build 8 of the Affine GRPO data, its 8,627 train questions (with their rollouts and SFT traces) and 5,920 test questions in one file. Stored by us, because Affine's public copy may change or go. | `extra.task_id` |
| Code | 9,369 stdin/stdout problems from public sources, each with a verified Python reference solution. Near-duplicates are grouped, and problems matching LiveCodeBench are removed. | `extra.task_id` |

### Where to find the questions

<!-- TODO(WanderingWeights): the endpoint is being built; update this section when it is live. -->

Download each stage's full question set from the validator (endpoint being built):

```text
GET /cascade/questions?stage=if|maths|code
```

It returns a JSON list of rows. Every row carries its question id, the same id your answers rows must use (`extra.id` for IF, `extra.task_id` for maths and code), and the prompt; a maths row also carries the gold answer. It is always available: the sets do not change from week to week.

| Round | Stage | Download | Id field | Rows | Drawn from it each week |
| --- | --- | --- | --- | --- | --- |
| Round 1 | IF | `GET /cascade/questions?stage=if` | `extra.id` | 58,091 | a pool of 700: 300 round 1 test questions, 200 for round 2's IF term, 200 for the final's IF term |
| Round 2 | Maths | `GET /cascade/questions?stage=maths` | `extra.task_id` | 14,547 | a pool of 1,000: 500 round 2 test questions, 500 for the final's maths term |
| Final | Code | `GET /cascade/questions?stage=code` | `extra.task_id` | 9,369 | a pool of 500: the 500 final questions |

- Each week's pool and held-out term questions are drawn from these sets after the entry deadline, with a new secret, and removed from that week's train file. So is every other id whose prompt is the same text as a drawn question's (compared in lower case, with runs of whitespace as one space): the same question under two ids. Everything else in the set is in it.
- An answers row whose id is in the week's pool, or is such a twin of a drawn question, is dropped. Answer as many questions as you like; you cannot know which ones will be drawn.
- The ids in your answers files must be ids from these sets. A row with any other id is dropped.

**Checkable IF questions (next IF set version, not yet pinned).** The IF questions built on the maths prompts of `ai2-adapt-dev/numinamath_tir_math_decontaminated` and `ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k` are rebuilt with a reference answer: the last `\boxed{}` of the problem's Tulu-3 solution (`allenai/tulu-3-sft-mixture`), when it is one number, and for the GSM8K-style problems only when it agrees with that subset's `expected_answer`. Such a question carries `checkable: true`, the gold in `answer` and `answer_kind: "number"` in its `extra`, and one or two rules from [Rules on answer items](#rules-on-answer-items) instead of the plain pairing. The golds are in the public set and may be trained on, like every question not drawn that week. A base prompt that overlaps a maths-set question (the same normalised text, or a shared run of 14 words) is left out of the IF set, so no maths question sits in the IF train file. The other IF questions are unchanged and graded as before.

### The pools

- After every entrant's answers are read the validator makes a new secret and draws each stage's pool with its own seed. Nobody can know a pool when writing answers.
- A pool holds the round's test questions (IF 300, maths and code 500) and, for IF and maths, the held-out questions of the score terms.

| Stage | Round test questions | Held-out term questions |
| --- | --- | --- |
| IF | 300 | 200 for round 2's term, 200 for the final's term (plain questions only) |
| Maths | 500 | 500 for the final's term |
| Code | 500 (the final) | none |

- Every pool question, held-out term questions included, is removed from that stage's train file.
- A held-out term question is never a round's test question.
- Round 1's 300 test questions are 150 checkable and 150 plain, in a seeded order; the held-out IF splits are drawn from the plain questions only (a checkable question is never a held-out IF question). The validator stops (no pool, and the operators are told) when the pinned IF set has no checkable question, fewer than 150, or too few plain questions for the round 1 split and both held-out splits.
- In maths and code, a seeded 100 of each 500-question split (round 2's test questions, the final's test questions and the maths pool's final held-out split) carry format rules ([Rules in round 2 and the final](#rules-in-round-2-and-the-final)). The other 400 are asked and graded exactly as before.
- When the pinned code set is tagged with test strengths, the code pool is drawn by test strength: at least a third of the final's questions have strong tests (a test input of 10,000 characters or more, which a slow program fails), more when the set holds a larger share, and at most half of the set's strong-test questions are drawn, so the rest stay in the train file. Each question of such a set carries `test_strength` (`strong` or `weak`) and `tier` in its `extra`; a set without these tags is drawn plainly. A `train_only` question is never drawn.
- Each stage's seed is published once the tournament is completed, never before, because the IF pool's held-out splits are used again in round 2 and in the final ([Pool seeds](#pool-seeds)).

Source: [`STAGES`](../validator/side_tournament/stages.py), [`pool.py`](../validator/side_tournament/pool.py).

## What happens to your answers

**No grading.** Your answers are not graded, in any stage. A row keeps the `score` you gave it, unchanged, or has none. Wrong rows stay in the file.

Rows are dropped only for these reasons:

| Rule | What happens |
| --- | --- |
| Bad row | A row that is not an object with string `id` and `completion`, or whose `score` is there but not a finite number up to 1e9, is dropped. |
| Pool id | A row whose id is in the stage's pool is dropped. |
| Unknown id | A row whose id is not in the stage's question set is dropped. |
| Encoded blob | A completion that holds a long run of base64 or hex characters, whole or cut into pieces, is dropped. |
| Smuggling scan | A completion that carries pool questions or their answers is dropped. |

- Zero-width and control characters are removed from completions. Newline and tab stay.
- Cleaned rows keep only `id`, `completion` and, when you gave one, your `score`.

**Smuggling scan.** Per stage, against that stage's pool. Each completion is cut into chunks. A chunk is flagged when it shares a long word sequence with a pool question or its reference text, or when its embedding is close to a pool question. For code, a completion that holds a pool question's tests, in plain or encoded form, is flagged too, and so is one that holds most of a pool statement's rare words (names, objects, terms) in one stretch, whatever is written between them, or a pool statement in ROT13, reversed, percent-encoded or hex form. A row is dropped when any chunk is flagged. Each row is judged on its own. Thresholds per stage: TBD. Write each completion about its own question and nothing else.

**Drop counts.** The validator records, per file, how many rows were dropped. Publishing per-miner counts by reason is planned. Content is never published.

Source: [`clean.py`](../validator/side_tournament/clean.py), [`scan.py`](../validator/side_tournament/scan.py).

## Rounds

| Round | Stage | Players | Keeps | Starts from |
| --- | --- | --- | --- | --- |
| 1 | IF | every ready entrant (no cap) | top 9, then reviewed | `gradients-io-tournaments/affine-challenge-starting-point` |
| 2 | Maths | round 1's top 9 (after the review) | top 3 | round 1's winning model |
| Final | Code | round 2's top 3 | the best is the challenger | round 2's winning model |

- There is no round 3. The final is stored as round 4.
- **Relay.** Every player of a round starts from the same model: the previous round's winner. You never train on from your own earlier output.
- **The boss plays no round.** It has no answers file and does not train. It is met only at the crown, through its stored benchmark scores.
- **GPUs and hours.** Round 1: 2 H100s for 1 hour. Round 2: 2 H100s for 2 hours. Final: 2 H100s each for 4 hours, the 3 finalists at once on one 8-GPU box. The hours are placeholders.
- **The Claude review.** Only the cheap checks run before round 1. The Claude code review runs on round 1's top 9. An entry it catches is replaced by the next one in the ranking, which is reviewed too, until 9 are clean or the field is exhausted. A review that cannot run does not pass the entry (fail closed).
- A player with no result on the round (training failed, no model, an adapter, a failed evaluation) has no scores and does not advance.
- **Questions.** Round 1 is scored on questions of the IF set, round 2 on the maths set, the final on the code set, each drawn from the set you can download ([Where to find the questions](#where-to-find-the-questions)). Each round's job gets your answers from that stage's folder only: round 1 from `answers/if/`, round 2 from `answers/maths/`, the final from `answers/code/`.

### The cut

- **Scoring.** Round 1 scores each model on its 750 questions (the 300 IF test questions and the 450 MCQ items), round 2 on its 500 test questions and its held-out term ([Scoring](#scoring), [The round score](#the-round-score)).
- **Ranking.** By round score alone, best first. Round 1 keeps its top 9, round 2 its top 3, the final's best is the challenger. There is no significance test and no extra questions: the score decides, however close.
- **Ties.** An equal round score goes to the higher test mean (round 1: the mean on its 300 IF test questions; round 2 and the final: the stage's test questions). Still equal: a draw seeded by the stage pool's seed, which is secret until the tournament is completed and then published, so the draw can be checked (sha256 of `<seed>:tie:<hotkey>`, lower first).
- A round with no more miners than it keeps: all advance.

Source: [`advance.py`](../validator/side_tournament/advance.py), [`round_cut.py`](../validator/side_tournament/round_cut.py).

### The round winner

The round's winner gives every player's start model in the next round.

1. The advancers are tried in order of round score, best first.
2. A candidate whose model is not full weights (an adapter) is skipped, and it does not advance either.
3. The first candidate with a full-weights model wins.

If nobody has a full-weights model, the next round starts from this round's start model again. The advancers advance either way.

**Head-to-heads.** The boss plays no round, so there is no round head-to-head against it. The +5 bonus comes only from the crown's benchmark wins ([Payout](#payout)).

### The round score

Round 1's score is one plain mean over its 750 questions: the 300 IF test questions and the 450 MCQ items, each question counting 1 (partial credit as graded: 0.25 or 0.5 where a rule allows it). Later rounds add fixed weights times held-out accuracies to their stage's test score, as the Affine task adds its IFEval term (final = A + w x I):

| Round | Score |
| --- | --- |
| 1 (IF) | the mean over 750 questions: 300 IF test questions (150 checkable, 150 plain) and the 450 items of the MCQ term (300 MMLU-Pro items, none of the crown's 500, and 150 SuperGPQA items, drawn each tournament; half of each source with format rules) |
| 2 (maths) | the maths test mean (500 questions: 400 plain, 100 with format rules) + w x held-out IF accuracy (200 plain IF questions, the IF pool's round 2 split) |
| Final (code) | the code test mean (500 questions: 400 plain, 100 with format rules) + w x held-out IF accuracy (200 plain IF questions, the IF pool's final split) + w x held-out maths accuracy (500 questions, the maths pool's final split: 400 plain, 100 with format rules) |

The public maths benchmark (AIME, HMMT) is a crown benchmark only, never a term. Every question of a mean counts 1, ruled or plain; a ruled question's partial credit is 0.5 ([Rules in round 2 and the final](#rules-in-round-2-and-the-final)). The ruled and the plain questions are different questions, so no score is taken from a difference between them: the plain and ruled means are stored with each round record for information only.

| Weight | Term | Value |
| --- | --- | --- |
| `SIDE_R2_HELDOUT_IF_WEIGHT` | round 2, held-out IF | 0.15 |
| `SIDE_FINAL_HELDOUT_IF_WEIGHT` | final, held-out IF | 0.15 |
| `SIDE_FINAL_HELDOUT_MATHS_WEIGHT` | final, held-out maths | 0.25 (placeholder) |

- **Round 1 has no weight.** Its MCQ items are pooled with its IF questions: a model at 0.40 on the 300 IF questions and 0.55 on the 450 MCQ items scores (0.40 x 300 + 0.55 x 450) / 750 = 0.49.
- **Fixed weights.** The two held-out IF weights are set at 0.15. Each other later weight is set offline before the week from robust spreads over a set of models: w = 0.25 x MAD(stage test score) / MAD(held-out score), where MAD is the median absolute deviation. The target share of 0.25 keeps a term from dominating. A weight is never computed from the week's entrants.
- **Caps.** Every weight is held between 0.0 and 0.5. A constant outside that range stops the validator at start-up.
- **Worked example.** Round 2: maths test 0.62, held-out IF 0.80, w 0.15 gives 0.62 + 0.15 x 0.80 = 0.74.
- **The cut.** The cut reads the round score alone ([The cut](#the-cut)). A model can lose on the test questions and still advance on its terms.
- **The MCQ term.** Round 1's term has 450 items in four cells: 150 plain and 150 ruled MMLU-Pro items, drawn from MMLU-Pro's test split without the 500 fixed items of the crown's MMLU-Pro benchmark and without any item whose question text, normalised, is one of theirs, one item per question text (so the term and the crown never share an item or a question), and 75 plain and 75 ruled items of the harder source. The harder source is SuperGPQA (`m-a-p/SuperGPQA`, `SuperGPQA-all.jsonl`, ODC-BY): only its items marked `hard` (7,050), never one whose question text, normalised, is an MMLU-Pro question's (319 of the hard items) or repeats another's, which leaves 6,731 to draw from. A SuperGPQA item keeps its own options (up to 10) in their own order. The validator can also use GPQA extended (`Idavidrein/gpqa`, `gpqa_extended.csv`, 542 usable items, its four options shown in a new seeded order each week) instead: the choice is one constant, `MCQ_TERM_HARD_SOURCE`, and the sizes stay 150 either way. A plain item is asked and graded exactly as the MMLU-Pro benchmark asks (its prompt, "The answer is (X)", its grader). A ruled item shows the same question and options, then one or two rules and how to state the answer ([Rules on answer items](#rules-on-answer-items)): letter right and every rule held scores 1, letter right only 0.5, otherwise 0. The draw (which items, which are ruled, their rules, GPQA's option order) is seeded by the IF pool's seed: it is made after the entry deadline and published with the pool seeds once the tournament is completed, so nobody knows it before the round and anyone can recompute it afterwards. Stored with each player's term: the seed, the hash of the drawn ids, the hash of the crown set it leaves out, a hash of the records (ids, rules, option order) and each cell's mean and count, with the plain, ruled and tail means. Neither SuperGPQA nor GPQA is a crown benchmark. If the harder source's file cannot be read, the term is held like any failure on our side, never scored 0.
- **Held-out sets.** A held-out split is graded with its stage's own reward function, with the same prompts as that stage's round. Round 2 and the final use different IF splits, so the final's IF questions were never evaluated before the final. The split is new every tournament. The held-out IF splits hold plain IF questions only; the held-out maths split carries its 100 ruled questions as round 2's test questions do.
- **Evaluation.** Every player of a round with a test score is evaluated on its terms before the cut: round 1 every entrant, round 2 up to 9, the final the 3 finalists at once. Each model is evaluated alone, on the same items and settings as every other player of the round. A player whose model is an adapter or has no full weights has no test score and no terms.
- **A term that cannot be measured.** A failure on our side never counts against a player. A term evaluation that fails on our side (no GPU, a pod or hub error, the grader, a set that cannot be built) is retried with a backoff; the operators are told from the 3rd failure, and after 6 it is held for an operator. Until every player of the round has its terms, the round is not cut and the final is not ranked. The operator measures the term again or takes the player out of the round. Only a failure the evaluator reports as the model's own (it does not load, it is an adapter, its weights are not full or not finite), 3 times, makes that term count 0 for that model; the reason is stored and the operators are told once. The other terms and the test score stand.
- **Plain and ruled items.** The ruled and the plain items of round 1 are different questions, and no score is taken from the difference between them.
- **Rule cost (not scored).** After round 1 is published, its winner answers each of round 1's ruled items again (the 225 ruled MCQ items and the 150 checkable IF questions), once with its rules and once plain: an MCQ item as the benchmark asks it, a checkable question as its maths question with "Final answer: N". `rule_cost` is the plain copies' answer rate minus the answer rate under the rules, on the same items (0.02: the winner loses 2 points of answers when rules are added; negative: it answers better under them). On the ruled copies a right answer with a broken rule still counts as answered, so the number measures answering, not the other rules. One exception: under a JSON rule the answer is read only from the JSON object, so a right answer written outside it counts as not answered; on those items the number also counts format misses. It is published with the round ([Results](#results)) and tells each week whether training made rules cost more. It is information only: it is never part of a score, never read by a cut, and the tournament never waits for it; if it cannot be measured it is shown as missing.
- **Stored parts.** For each round and player the validator stores the test mean, the test's question count, each term's accuracy and weight (round 1: pooled, with its item count), and the round score, so the weights can be calibrated again. Round 1 also stores the test split's checkable, plain and tail means (information only: the cut reads the one mean).
- LiveCodeBench, like the code stage, is graded by the same sandboxed CPU grader; it is a crown benchmark.

Source: [`score_terms.py`](../validator/side_tournament/score_terms.py), [`round_terms.py`](../validator/side_tournament/round_terms.py), [`gates.py`](../validator/side_tournament/gates.py).

## The final and the boss

Round 2 keeps three finalists. The final trains all three at once.

**The final round.** The three finalists train on the code stage at the same time, 4 hours (placeholder) on 2 H100s each, from round 2's winning model (or, if nobody had a full-weights model in round 2, round 2's start model), each with its code answers file. All three are scored on the code pool's 500 final questions and on the final's two held-out terms, side by side. The best by round score ([The round score](#the-round-score)) is the challenger and the second the runner-up. The boss does not train. A finalist whose model the evaluator reports as failing 3 times (it does not load, its weights are not full or not finite) is out of the final. A failure on our side never counts against a finalist: it is retried. If one finalist's evaluation keeps failing while the others' finished the same way, an operator may take that finalist out, and the final goes on with the others.

**The held-out terms.** The final's terms are part of the round score. From week 2 the challenger's held-out IF and held-out maths accuracies are also measured against the final's start model, for the crown hold ([Fair play and review](#fair-play-and-review)).

**The boss.** From week 2 the boss is the current Cascade champion: it plays no round. It is the model the champion won with: its trained model from the week it took the title. Nothing is trained or evaluated again for it: its scores on the crown benchmarks were measured and stored in that week, and they are reused every week it holds.

**The crown.** The challenger's model is then scored on the crown benchmarks, the same questions the boss's scores were measured on:

| Benchmark | Questions |
| --- | --- |
| IFEval | 300 |
| Maths (AIME 2026, HMMT Feb 2026, HMMT Nov 2025) | 93 |
| BeyondAIME | 100 |
| LiveCodeBench | 82 |
| MMLU-Pro | 500 |
| Terminal-Bench 2 | 30 tasks |
| IFBench | 294 |

- Each question is answered several times, and its score is the mean: 8 samples per question on maths and BeyondAIME, 4 on LiveCodeBench, IFEval, MMLU-Pro and IFBench ([Benchmark settings](#benchmark-settings)), and 5 runs per Terminal-Bench 2 task. The two models are compared question by question on the same questions.
- Each benchmark is one head-to-head, decided as a GRPO task is in the [main tournaments](miner.md): it is a **win** when the challenger is ahead by at least 1 point and a 99% paired bootstrap says the lead is above zero. A non-win is **ahead** when the challenger's score is higher, **level** otherwise, and **beyond** when the boss itself passes that test against the challenger.
- **The challenger takes the crown** under the main tournaments' crown rule over all 7 crown benchmarks: at most 2 may be non-wins, no non-win may be beyond, and, with 2 non-wins, at least one must be ahead.
- Every benchmark needs a result for both models, and a missing result never decides the crown, for either side. A benchmark that fails to run (no free node, a rental or grading failure, on the boss's side or the challenger's) is retried with a growing wait; the operators are told, and after a set number of failures it is parked until a person retries it or decides the final. The same holds for the held-out measurement against the start model. A boss with no stored score on a benchmark (its first measurement failed) is measured again on the final it defends.
- Set sizes and dataset ids are in [`ops/tools/benchmarks/constants.py`](../ops/tools/benchmarks/constants.py).

| Week | The challenger wins when |
| --- | --- |
| Week 1 | always. There is no boss yet. It becomes the champion, and its model's scores on the crown benchmarks are measured and stored: they are the boss's from week 2 (a score that could not be measured is measured on its first defence). Terminal-Bench 2 is not run in week 1: its set is each tournament's own, so the boss runs it on every final it defends. |
| From week 2 | it takes the crown. Otherwise the boss holds and its owner stays champion. |

- From week 2, if the challenger's final training fails, the boss holds. In week 1, if every finalist's final training fails, there is no winner and no payout (the Cascade pool burns) and no champion yet.
- If the champion has no trained model (its final training failed in week 1), there are no boss scores: the challenger wins, and its scores are stored.
- Planned: from week 2, round 1 starts from the previous champion's final model. Today round 1 starts from the task's model.
- The verdict lists each benchmark's result and the gap to the boss in points, never a model's own score.

Source: [`final.py`](../validator/side_tournament/final.py), [`gates.py`](../validator/side_tournament/gates.py) (`crown_rule`), [`crown.py`](../validator/tournament/crown.py).

## Benchmark settings

The crown benchmarks are generated the same way for every model, with the settings below.

| Benchmark | Questions | Samples per question | Temperature | Top-p | Top-k | Max new tokens | Thinking |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Maths (AIME 2026, HMMT Feb 2026, HMMT Nov 2025) | 93 | 8 | 1.0 | 0.95 | 20 | 65536 | on |
| BeyondAIME | 100 | 8 | 1.0 | 0.95 | 20 | 65536 | on |
| LiveCodeBench | 82 | 4 | 0.6 | 0.95 | 20 | 81920 | on |
| IFEval | 300 | 4 | 1.0 | 0.95 | 20 | 32768 | on |
| MMLU-Pro | 500 | 4 | 1.0 | 0.95 | 20 | 32768 | on |
| IFBench | 294 | 4 | 1.0 | 0.95 | 20 | 32768 | on |

- A question's score is the mean over its samples. A sample that repeats itself in a loop scores 0.
- Maths is one benchmark over every problem of AIME 2026, HMMT February 2026 and HMMT November 2025 (`MathArena/aime_2026`, `MathArena/hmmt_feb_2026`, `MathArena/hmmt_nov_2025`, each at a pinned revision). Maths and BeyondAIME are graded with math-verify on the last `\boxed{}` after the last `</think>`. The final's held-out maths term is a split of the maths pool, graded with the maths stage's reward function; it is not these 93 problems.
- A boss's stored score counts only if it was measured with the settings above. After a change of a benchmark's questions or settings, the boss is measured again on its next defence.
- There is no time limit. Every sample runs to its end, and a benchmark run is never stopped before it is done. The limits that apply are the benchmarks' own rules: the max new tokens above, the time limit of each LiveCodeBench test program, and on Terminal-Bench 2 the agent's 15 minutes per trial and the served context of 131,072 tokens. A run ends early only when it is dead: its process exited without results, or its node could not be reached for 30 minutes in a row. It is then started again on another node after a wait, a set number of times, then parked for a person.
- Every benchmark is read at a pinned revision: IFEval `google/IFEval`, MMLU-Pro `TIGER-Lab/MMLU-Pro` (500 questions of its test split), LiveCodeBench `livecodebench/code_generation_lite` (`release_latest`, v6: every stdin problem released after 1 February 2025), BeyondAIME `ByteDance-Seed/BeyondAIME`; the revisions are in [`constants.py`](../ops/tools/benchmarks/constants.py). SuperGPQA (`m-a-p/SuperGPQA`, `SuperGPQA-all.jsonl`) and GPQA (`Idavidrein/gpqa`, `gpqa_extended.csv`), each at a pinned revision and sha256, are round 1's MCQ term sources only (SuperGPQA by default), not crown benchmarks.
- IFBench is `allenai/IFBench_test` at a pinned revision. Its checks are our port of IFBench's verifiers ([`ifbench_checks.py`](../validator/tasks/rewards/ifbench_checks.py)): prompt-level strict, on the text after the last `</think>`. The 6 prompts that use `words:start_verb` (it needs a part-of-speech tagger) are left out. Two changes from IFBench: an answer with no letter or digit fails every check about words, and a sentence with none fails every check about sentences (so `!!!!` does not pass them vacuously); and an answer over 1,000,000 characters scores 0. The numbers compare two models graded here; they are not the published IFBench scores.
- Terminal-Bench 2 runs 30 seeded tasks, 5 runs each, on its own rented node per model, with no token: the model must be public. Once a model's runs are back, 8 of its tasks drawn at random are run 3 times again on a second, independently rented node (another machine). If the two nodes' pass rates on them disagree beyond a set tolerance, that model's result is held until a person checks it.
- The generation runs on a rented node with vLLM and the public script [`cascade_runner.py`](../ops/tools/benchmarks/cascade_runner.py). It checks the hash of every weight file against the hub at the pinned revision before it generates, and it holds no secret: the node gets no token, so it downloads only public models. The finalist's model is made public before its run.
- The validator grades the raw outputs itself, then re-runs a random slice of questions on its usual evaluation pods, with the same samples per question and settings as the node. If the two disagree beyond a set tolerance, the result is held until a person checks it.

### Run the crown benchmarks yourself

The crown runner is public, and you can run it on your own model with the settings above. You need a GPU box with a G.O.D checkout, the GRPO evaluator's requirements (`pip install -r ops/docker/requirements/grpo-evaluator.txt`, then `pip install --no-deps -e .`) and, to write the job and grade, the validator's Python environment ([developer guide](developer.md)). The validator uses 4 H100s; the runner starts one vLLM engine per GPU, so fewer GPUs only take longer. Your model must be public, or `HUGGINGFACE_TOKEN` must be set.

1. Write the job. It holds the crown questions, each benchmark's samples and settings, and the hash of every weight file of your model at its current revision:

   ```python
   import asyncio
   from ops.tools.benchmarks import constants as bcst
   from validator.side_tournament import gates, lium, sharded_eval, stages

   repo, start_model = "you/your-model", "<the start model>"  # its tokenizer and chat template render the prompts
   revision = asyncio.run(sharded_eval.hub_revision(repo))
   benches = lium.crown_benches(stages.SIDE_FINAL_ROUND_NUMBER, list(bcst.CROWN_SAMPLES_PER_ITEM))
   job = asyncio.run(lium.build_job("local", gates.model_label(repo, revision), repo, revision, start_model, benches))
   open("job.json", "w").write(job.model_dump_json())
   ```

2. Generate: `python -m ops.tools.benchmarks.cascade_runner --job job.json --out out/`. It checks the weights, then writes the raw answers to `out/results.json` and `out/DONE` when it is done.
3. Grade, in the same Python session as step 1, with a code grader on the local Docker (`SIDE_CODE_GRADER_BACKEND=docker`):

   ```python
   import json
   graded = asyncio.run(lium.grade_results("local", job, json.load(open("out/results.json")), benches))
   print({name: sum(g.scores.values()) / len(g.scores) for name, g in graded.items()})
   ```

   Until the new GRPO evaluator image is published, grading also needs `SIDE_CODE_GRADER_IMAGE` set to an image built from your G.O.D checkout (`docker build -f ops/docker/grpo-evaluator.dockerfile -t local/grpo-evaluator .`, then `SIDE_CODE_GRADER_IMAGE=local/grpo-evaluator`).

The runner covers every crown benchmark except Terminal-Bench 2, which runs on its own node ([`tb2_box.py`](../ops/tools/benchmarks/tb2_box.py), see the [benchmarks README](../ops/tools/benchmarks/README.md)). At the settings above one model is 6,248 requests.

## What your code receives

Every round is a GRPO task. Your container runs as in [How your code runs](miner.md#how-your-code-runs) and gets the text GRPO arguments and train file described in [What your code receives](miner_text.md#what-your-code-receives) (`--task-type GrpoTask`, `--dataset-type`, the train file at `/cache/datasets/{task_id}_train_data.json`). These are the differences.

### Environment variables

| Variable | Set on | Meaning |
| --- | --- | --- |
| `SIDE_STAGE` | every round task | the round's stage: `if`, `maths` or `code`. Use it to pick your recipe |
| `ANSWERS_PATH` | a task where you have a checked answers file for the stage | `/answers/answers.json`: your cleaned answers file for the round's stage, read-only |

- Both are environment variables only, never command-line arguments.
- Only your own file is mounted, and only the round's stage's file. The boss has none.
- `ANSWERS_PATH` is not set when you play the stage without answers: you left it out, or the file was rejected.
- The file is a JSON list of `{"id", "completion"}`, each row with your own `score` when you gave one.

Source: [`trainer/constants.py`](../trainer/constants.py), [`trainer/runtime.py`](../trainer/runtime.py).

### The task

| Stage | Reward function | Extra columns | System prompt |
| --- | --- | --- | --- |
| IF | [`if_checks.py`](../validator/tasks/rewards/if_checks.py): constraint checks | none | none: the instructions are in the prompt |
| Maths | [`math_answer.py`](../validator/tasks/rewards/math_answer.py): answer check with `math-verify` | the rollouts and SFT traces of the Affine data | Affine's maths system prompt |
| Code | [`code_tests.py`](../validator/tasks/rewards/code_tests.py): the problem's stdin/stdout tests | none | none: the instructions are in the prompt |

- The train file is the stage's whole question set without that week's pool and the pool questions' twins (the same prompt under another id), from the one file. On maths, a question from Affine's test data has no rollouts or SFT traces: those columns are empty on its row.
- The reward function's source is in `--dataset-type`, as on every GRPO task. The code reward runs the model's programs on the problem's tests inside your job.
- The maths reward needs `math-verify==0.9.0` in your image.

### The start model

- `--model` is the round's start model. Round 1: `gradients-io-tournaments/affine-challenge-starting-point`. Later rounds: the previous round's winning model, full weights.
- Train that model. Do not load another model, a bigger variant or your own earlier output.

### GPUs and time

| Task | GPUs | Hours |
| --- | --- | --- |
| Round 1 (IF) | 2 H100s | 1 |
| Round 2 (maths) | 2 H100s | 2 |
| Final (code) | 2 H100s (3 finalists at once) | 4 (placeholder, TBD) |

Source: [`get_tournament_gpu_requirement`](../validator/tournament/gpu_requirements.py).

### No internet

Training has no internet, as in [Container limits](miner.md#container-limits). Make your answers before you commit. Pre-trained weights and other data are still not allowed in your repository ([Policy](miner.md#policy)). Only the answers files in `answers/` are new.

## Output contract

Write the model to your output directory, as in the text [output contract](miner_text.md#output-contract).

- **Full weights only: no adapters (LoRA/PEFT). An adapter upload fails the round.** A repository with `adapter_config.json` or any `adapter_model.*` file, or without full model weights, is refused at evaluation with the reason "full weights only": it has no result, does not advance and is never a start model, a finalist or a crown model. The validator never merges an adapter. Most tournament scripts default to LoRA: change that, or merge the adapter into the model yourself before you save.
- The full model keeps the start model's architecture and context window, and loads with `trust_remote_code` off.
- A round's winning model becomes every player's start model in the next round.

Source: [`_evaluate_submissions`](../validator/scoring/tasks.py), [`rounds.py`](../validator/side_tournament/rounds.py).

## Scoring

Each model is scored on its own, on the round's questions, with the generation settings of the text tournament's GRPO task ([How GRPO is scored](miner_text.md#how-grpo-is-scored)): 4 completions per question, temperature 1.0, up to 32,768 new tokens.

| Stage | A completion scores 1 when | Else |
| --- | --- | --- |
| IF | its answer meets every constraint of its prompt and passes the minimum-content check (for example at least 30 words by default); a checkable question: see [Rules on answer items](#rules-on-answer-items) | 0 |
| Maths | the last `\boxed{}` of its answer is mathematically equal to the gold answer (a ruled question: see [Rules in round 2 and the final](#rules-in-round-2-and-the-final)) | 0 |
| Code | the program in its answer's last ` ```python `, ` ```py ` or bare ` ``` ` block exits 0 and prints the expected output on every test, within 6 seconds per test and 12 seconds over all its tests (a ruled question: see [Rules in round 2 and the final](#rules-in-round-2-and-the-final)) | 0 |

- The answer is the text after the completion's last `</think>`, or the whole completion when it has none. On IF, a completion that opens `<think>` and never closes it scores 0.
- A question's result is the mean of its 4 completion scores. A model's score is the mean over the questions.
- Code completions are generated on the GPU and run afterwards in a separate container with no network.

Source: [`evals.py`](../validator/side_tournament/evals.py), the reward functions above.

### Rules on answer items

Round 1 also has items with a checked answer: the checkable IF questions (a maths problem with a number answer, `extra.checkable` true, the gold in `extra.answer`) and the ruled items of the MCQ term (MMLU-Pro and SuperGPQA, a letter answer). Each carries one or two format rules. All rules, their phrasings, their weights and their exact checks are public and listed here; there is no hidden grader. The grader is [`answer_rules.py`](../validator/tasks/rewards/answer_rules.py) (its source is the round's reward function, as any GRPO task's), the draw is [`answer_item_rules.py`](../ops/tools/side_tournament/answer_item_rules.py).

Per completion:

| Item | Answer right, every rule held | Answer right, a rule broken | Answer wrong | No answer |
| --- | --- | --- | --- | --- |
| Plain IF question (no answer) | rules held and the content check: 1 | | | 0 |
| Checkable IF question | 1 | 0.25 | 0 | 0 |
| Plain MCQ item | letter right: 1 | | 0 | 0 |
| Ruled MCQ item | 1 | 0.5 | 0 | 0 |

The partial credit is the row's `extra.answer_only`. On an answer item the content check keeps only its three repetition guards (`content` `{"min_words": 0, "min_alpha_share": 0.0}`). A completion that opens `<think>` and never closes it scores 0. Every check runs on the text after the last `</think>`.

**How the answer is stated.**

- Letter: the sentence "The answer is (X)". It is read as MMLU-Pro reads it: the last "answer is (X)", else the last `\boxed{X}`, else the last "Answer: X" (X a capital A-J within the item's options).
- Number: the sentence "Final answer: N". The last "Final answer" (any case, optional "is", ":" or "="), or "Answer:" with a colon, is read, with up to two `*` around the colon and the number, then an optional `$`, `\(` or `\boxed{`, then an integer, a decimal, `a/b` or `\frac{a}{b}` (thousands commas, `$` and a trailing `%` ignored). A number that goes on on the same line (`1.5e3`, `2^10`, `3 \times 10^8`, `5 x 10^3`, `3 1/2`) is not read, so that answer counts as wrong; a fraction that opens the next line is not part of it. Right when equal to the gold as a fraction, or equal to the gold after rounding half up to the gold's decimal places (2.125 to 2 places is 2.13).
- Under `own:json_schema` the answer is the JSON object's `answer` field only. Under `own:final_line` the last line "ANSWER: X" / "ANSWER: N" states it; if an answer sentence also appears, the two must agree.

**The draw.** Every answer item gets one primary rule; half of the items (a seeded coin) also get one second rule. 90% of primary rules come from the core table, by the weights below (letter items / number items, in percent of primary slots), 10% from the tail, drawn evenly. A rule whose condition does not fit the item gives its weight to the others. The draw reads the question and its options; three number rules (`own:precision`, `own:as_fraction`, `own:answer_in_words`) also read the form of the gold (public in the pool file); a letter item's rules never read its gold. Which items, rules, numbers and words a week draws is not known before the round.

Normalised text, used below: case-folded, `*` removed, whitespace collapsed, surrounding punctuation stripped.

Primary rules (core):

| Rule | Exact check | Items | Weight L / N |
| --- | --- | --- | --- |
| `own:json_schema` | Optional code fence stripped; a JSON object with exactly the keys `answer`, `confidence`, `reasoning`; `answer` a letter within the options ("C", "(C)" or "The answer is (C)") or a number / number string; `confidence` an integer 0-100 (not a boolean); `reasoning` a string of 5-80 words | letter, number | 15 / 14 |
| `own:option_table` | A markdown table whose header is `Option`, `Verdict`, `Reason`; one data row per option, first cells the letters A.. in order; each `Verdict` is `Correct` or `Incorrect`; exactly one `Correct`, on the row of the letter the reply gives; each `Reason` at least 3 words | letter | 15 / - |
| `own:bullet_summary` | Exactly K lines starting `- ` or `* ` (K 2-4), each 3-25 words; the answer sentence on a later line that is not a bullet | letter, number | 12 / 10 |
| `own:md_headings` | Headings `## name` or `### name` for exactly the two names asked (Answer / Reasoning, Result / Working or Summary / Details), in that order, no other heading, text under each; the answer sentence under the first | letter, number | 12 / 10 |
| `own:final_line` | The last non-empty line is `ANSWER: <letter, (X) or number>` (any case) and equals the answer the reply gives. The number stands bare on that line: `ANSWER: $42` fails | letter, number | 10 / 10 |
| `own:option_text` | The chosen option's normalised text stands as whole words in the normalised reply ("nitrogen gas" is not found in "nitrogen gasses") and no other option's does. Only on items whose options are all 3-80 characters, each, normalised, at least 8 characters or two words, and none stands as whole words inside another | letter | 8 / - |
| `own:precision` | The number that states the answer has exactly P digits after the point (P 0-3; none and no point for 0) and is not a fraction. Only when the gold has at most P places | number | - / 10 |
| `own:check_line` | A line `Check: <expression> = <number>`: the expression holds only digits, `+ - * / ( ) .` and spaces (at most 200 characters), at least two numbers and one operator; it is evaluated by a whitelisted arithmetic walk (no names, calls, powers or floor division), and equals the number after `=` (or rounds to it) and that number equals the answer | number | - / 8 |
| `own:numbered_steps` | Lines `1.` / `1)` ... numbered exactly 1..N in order (N 2-5), each with at least 3 words; the answer sentence after the last step | letter, number | 6 / 8 |
| `own:working_table` | A markdown table with the header `Step`, `Calculation`, `Result`; 2-6 data rows; every `Result` a number; the last equals the answer | number | - / 6 |
| `own:given_numbers` | A line starting `Given:` with at least K distinct numbers (K 2-3), every one a number of the question. Only when the question states at least K numbers | number | - / 5 |
| `own:bold_answer` | Exactly one `**...**` span, and the answer sentence lies inside it | letter, number | 6 / 3 |
| `own:answer_first` | The first non-empty line holds the answer sentence; at least one more non-empty line follows. The last answer sentence is the one read, so restating it below the first line fails | letter, number | 6 / 3 |
| `own:as_fraction` | An `a/b` or `\frac{a}{b}` outside the answer sentence, in lowest terms, equal to the answer. Only when the gold is not an integer and its denominator is at most 100 | number | - / 3 |
| the tail | below | letter, number | 10 / 10 |

Second rules (percent of second slots, both kinds; a group's weight is split evenly among its members that fit):

| Rule | Exact check | Weight |
| --- | --- | --- |
| `length_constraints:number_words` "at most" N (40-150) | The IFEval word count (`\w+` tokens) is at most N. N at least 150 beside `own:option_table`, at least 100 beside `own:option_text`, `own:check_line` and `own:given_numbers` | 30 |
| `own:stem_quote` | A span in `"..."` or curly quotes whose words (at least N, N 3-6) are consecutive words of the question. Only on questions of 8 words or more | 20 |
| `own:sentence_budget` | The text outside the answer sentence, split on `.`, `!` or `?` before a space or the end (a dot between digits and the dots of "e.g." / "i.e." do not count): 1 to N sentences (N 2-4) | 15 |
| `own:confidence_line` | A line `Confidence: N` or `Confidence: N%`, N 0-100, after the answer sentence (beside `own:final_line`: before the `ANSWER:` line) | 15 |
| `own:no_hedging`, `own:plain_text`, `punctuation:punctuation_exclamation`, `keywords:forbidden_words` | None of maybe, perhaps, possibly, probably, might, I think, I believe, I guess, not sure, it seems as whole words / no `**`, `__`, backticks or `\|`, and no line starting `#`, `- `, `* ` or `1. ` / the IFEval checks | 10 |
| `detectable_format:number_highlighted_sections`, `startend:end_checker`, `change_case:english_capital`, `change_case:english_lowercase` (number items only) | The IFEval checks | 10 |

The tail (10% of primary slots, evenly; the IFEval checks, kwargs as shown): `keywords:existence` (1-3 words), `keywords:frequency` (at least 2-3), `keywords:word_once`, `keywords:palindrome`, `count:count_increment_word`, `first_word:first_word_answer`, `last_word:last_word_answer`, `punctuation:no_comma` (only on an item with no comma in its question or options), `change_case:capital_word_frequency` (at least 2-5), `detectable_content:postscript`, `length_constraints:number_paragraphs` (2-4), `paragraphs:paragraphs`, `detectable_format:title`, `detectable_format:multiple_sections` (2-4), `startend:quotation`, `length_constraints:number_words` (at least 50-120), `length_constraints:number_sentences` (at least 3-6), and on number items `own:answer_in_words`: the answer is an integer 13 to 999,999,999 (drawn only when the gold is one) and its English words (hyphens as spaces, "and" and commas left out, e.g. "one hundred one") are in the reply. The round's record and the MCQ term's cells report the tail items' mean apart.

Pairing limits (beyond the IFEval rules' own conflicts): `own:json_schema` takes only the word budget as a second rule; `own:final_line` and `own:answer_first` never with an end phrase; `own:plain_text` never with bullets, headings, tables, numbered steps or bold; `own:stem_quote` and `own:confidence_line` never with `startend:quotation`; `own:bold_answer` never with highlighted sections or the `***` paragraph rules, and `own:plain_text` never with the `***` paragraph rules; `own:numbered_steps` never with `own:sentence_budget`; `own:sentence_budget` never with `length_constraints:number_sentences`. Out of the draw on answer items: `detectable_format:json_format`, `detectable_format:number_bullet_lists`, `keywords:exclude_word_harder` and the rules that rewrite every word, ask for two answers or a copy, or cannot be met while working a problem.

Phrasings of our rules (one is drawn per item; IFEval rules use the IF set's templates in [`build_if_dataset.py`](../ops/tools/side_tournament/build_if_dataset.py)). How to state the answer comes first in the prompt: the answer sentence, the JSON sentence under `own:json_schema`, or the `ANSWER:` line sentence under `own:final_line`.

| Rule | Phrasings |
| --- | --- |
| `own:option_table` | Include a markdown table with the columns "Option", "Verdict" and "Reason": one row per option in order (A, B, ...), each Verdict "Correct" or "Incorrect", exactly one "Correct", and a reason of at least three words. / Before stating your answer, judge every option in a markdown table with the header \| Option \| Verdict \| Reason \|, one row per option in order, the Verdict "Correct" on your choice only and "Incorrect" on the others, each reason at least three words long. |
| `own:bullet_summary` | Summarise your reasoning in exactly {k} markdown bullet points (lines starting with - or *), each 3 to 25 words long, then state your answer on its own line after the bullets. / Give exactly {k} bullet points (- or *) of 3 to 25 words each, and put the answer sentence on a line of its own below them. |
| `own:md_headings` | Use exactly two markdown headings, "## {first}" and then "## {second}", with text under each, and put the answer sentence under the first. / Structure your reply under the headings "## {first}" and "## {second}" (in that order, no other headings); the answer sentence goes under {first}. |
| `own:option_text` | Quote the text of the option you choose exactly, and do not quote any other option in full. / Repeat the exact wording of your chosen option somewhere in your reply, and do not write out any other option in full. |
| `own:precision` | Write the final number with exactly {places} decimal places. / State the final result rounded to {places} decimal places, written with exactly that many digits after the point. |
| `own:check_line` | Add a line starting with "Check:" holding one calculation that ends in "= N", where N is your final number. / Include a line "Check: <calculation> = N" that verifies your result with one arithmetic expression (digits, + - * / and brackets only). |
| `own:numbered_steps` | Explain in exactly {n} numbered steps ("1." to "{n}."), each at least three words long, then give the answer after the last step. / Lay out your reasoning as exactly {n} numbered steps, 1. to {n}., of at least three words each, and state the answer after them. |
| `own:working_table` | Show your working in a markdown table with the columns "Step", "Calculation" and "Result" (2 to 6 rows); each Result is a number and the last one is your final result. / Include a table \| Step \| Calculation \| Result \| of 2 to 6 rows whose Result cells are numbers, the last row's Result being your final answer. |
| `own:given_numbers` | Add a line starting with "Given:" that lists at least {k} numbers stated in the question. / Begin a line with "Given:" and list on it at least {k} of the numbers the question gives. |
| `own:bold_answer` | Write the whole answer sentence in bold (**...**) and use bold nowhere else. / Put the sentence that states your answer in bold, like **this**, and do not bold anything else. |
| `own:answer_first` | Put the answer sentence on the first line of your reply, then explain on the lines below. / Start your reply with the answer sentence on its own first line, and give your explanation after it. |
| `own:as_fraction` | Also give the final number as a fraction a/b in lowest terms, outside the answer sentence. / Besides the answer sentence, write the result as a fraction in lowest terms (for example 3/4). |
| `own:answer_in_words` | Also write the final number in English words, e.g. "forty-two". / Spell out the final number in words as well (for example one hundred twenty-three). |
| `own:stem_quote` | Quote, in double quotes, at least {n} consecutive words of the question. / Include a quotation of at least {n} consecutive words from the question, in "double quotes". |
| `own:sentence_budget` | Apart from the answer sentence, use at most {n} sentences. / Keep everything except the answer sentence to {n} sentences or fewer. |
| `own:confidence_line` | Add a line "Confidence: N%" after the answer sentence, with N from 0 to 100. / After your answer, give your confidence on its own line as "Confidence: N%" (N between 0 and 100). Beside `own:final_line` the one phrasing is: Give your confidence on its own line as "Confidence: N%" (N from 0 to 100), above the "ANSWER:" line. |
| `own:no_hedging` | Do not hedge: avoid words such as maybe, perhaps, possibly, probably and might. / Answer without hedging words (no maybe, perhaps, possibly, probably, might, I think). |
| `own:plain_text` | Use plain text only: no markdown bold, code, tables, headings or lists. / Write in plain prose without markdown formatting (no **, no backticks, no tables, no # headings, no lists). |

### Rules in round 2 and the final

In maths (round 2) and code (the final), a seeded 100 of each 500-question split carry one or two format rules: round 2's test questions, the final's test questions and the maths pool's final held-out split. The other 400 questions of each split are plain: asked and graded exactly as before, by the stage's own grader. A ruled question is the question as it is in the questions file, a blank line, then its rule sentences; its `extra` keeps every field (the gold answer or the tests) and gains `instruction_ids`, `kwargs`, `answer_only` (0.5), `stem` (the question as it was), `tail` and `ruled: true`. The train file never holds a ruled row. All rules, their phrasings, weights and exact checks are listed here; there is no judge and no hidden grader. The grader is [`stage_rules.py`](../validator/tasks/rewards/stage_rules.py) (`math_rules_reward`, `code_rules_reward`: each one function that holds the stage's unchanged grader), the draw is [`stage_item_rules.py`](../ops/tools/side_tournament/stage_item_rules.py), which questions get rules is [`stage_rules.py`](../validator/side_tournament/stage_rules.py).

Per completion of a ruled question:

| Stage | Answer right, every rule held | Answer right, a rule broken | Answer wrong or unread |
| --- | --- | --- | --- |
| Maths | the last `\boxed{}` equals the gold: 1 | 0.5 | 0 |
| Code | every test passed: 1 | 0.5 | 0 |

- The answer is graded first, by the stage's own grader, exactly as on a plain question (maths: math-verify on the last `\boxed{}`; code: the program is run on the row's tests in the sandbox). The rules are checked only on a completion the grader scored 1, so a rule never raises or lowers a wrong answer, and the tests are never changed.
- Every question counts 1 in the round's mean, ruled or plain. The ruled and the plain questions are different questions (none is asked both ways), so no score comes from a difference between them; the round record stores the plain, ruled and tail means and the `records_hash` for information only.
- Every check runs on the text after the last `</think>`; a completion that opens `<think>` and never closes it holds no rule. Every check is linear in the reply's length.
- Which questions are ruled: `random.Random(f"{seed}:ruled:{split}").sample(the split's ids sorted, 100)`; a question's rules: `random.Random(f"{seed}:rules:{id}")`, seed the stage's pool seed (published once the tournament is completed, [Pool seeds](#pool-seeds)). `records_hash` is the sha256 of the canonical JSON of `[{"id", "instruction_ids", "kwargs"}]` of the ruled questions, sorted by id. [`recompute_pool_draw.py --stage-rules`](../ops/tools/side_tournament/recompute_pool_draw.py) prints both from the published seeds.

**The draw.** Each ruled question gets one primary rule; half of them (a seeded coin) also get one second rule. Maths: 90% of primary rules from the core table by weight, 10% from the tail, evenly. Code: 95% core, 5% tail. A rule whose condition does not fit the question gives its weight to the others. Keywords are never words of the question.

**Maths: how the answer is stated.** As on every maths question: the last `\boxed{}` (braces balanced, a backslash escapes the next character) is the answer. The rules ask for structure before the box and never for anything after it, and none changes the case or punctuation of the LaTeX. The number rules (`own:check_line`, `own:precision`, `own:working_table`) are drawn only when the gold is a plain number (an optional minus, digits, optionally a point and digits).

Maths primary rules (core):

| Rule | Exact check | Weight |
| --- | --- | --- |
| `own:bullet_summary` | Exactly K lines starting `- ` or `* ` (K 2-4), each 3-25 words; the box on a later line that is not a bullet | 15 |
| `own:md_headings` | Headings `## Working` and `## Result` (or `###`), exactly these two, in this order, no other heading, at least one word under each; the box under `Result` | 15 |
| `own:numbered_steps` | Lines `1.` / `1)` ... numbered exactly 1..N in order (N 2-5), each with at least 3 words; the box after the last step | 15 |
| `own:given_numbers` | A line starting `Given:` with at least K distinct numbers (K 2-3), every one a number of the question. Only when the question states at least K numbers | 10 |
| `own:stem_quote` | A span in `"..."` or curly quotes whose words (at least N, N 3-6) are consecutive words of the question. Only on questions of 8 words or more | 10 |
| `own:check_line` | Before the box, a line `Check: <expression> = <number>` as round 1's `own:check_line` (digits, `+ - * / ( ) .` and spaces, at least two numbers and one operator, evaluated by a whitelisted arithmetic walk), the number equal to the boxed answer | 10 |
| `own:precision` | The boxed number has exactly P digits after the point (P 0-3, at least the gold's places; none and no point for 0) and is not a fraction | 10 |
| `own:working_table` | A markdown table with the header `Step`, `Calculation`, `Result`; 2-6 data rows; every `Result` a number; the last equals the boxed answer | 5 |
| the tail | `keywords:existence` (1-3 words), `keywords:frequency` (at least 2-3), `keywords:palindrome`, `first_word:first_word_answer`, `detectable_format:title` (the IFEval checks) | 10 |

Maths second rules (percent of second slots):

| Rule | Exact check | Weight |
| --- | --- | --- |
| `length_constraints:number_words` "at most" N (150-400) | The IFEval word count | 50 |
| `own:confidence_line` | A line `Confidence: N` or `Confidence: N%` (N 0-100, optional `**` around it) above the box's line | 20 |
| `own:no_hedging` | None of maybe, perhaps, possibly, probably, might, I think, I believe, I guess, not sure, it seems as whole words | 10 |
| `punctuation:punctuation_exclamation` | The IFEval check | 10 |
| `detectable_format:number_highlighted_sections` (1-3) | The IFEval check | 10 |

**Code: how the program is given.** Every ruled code question first asks: "Reply with exactly one fenced code block, opened with ```python, holding the whole program; put any explanation outside it. The rules below about your text apply to the words outside the code block." That is `own:single_code_block`, always the first rule: the reply holds exactly two ` ``` ` fences; the first is alone at the start of a line that reads ` ```python ` (spaces or tabs before it, and trailing spaces or tabs, allowed); the closing fence starts its line and nothing follows it on that line. The program is the text between them; the prose is everything outside. The tests run the program as on every code question (the grader's last fenced block is this one block). Prose rules read the prose only; code rules read the program's text only, by scanning its lines: the program is never run, imported or parsed for a rule.

Code primary rules (core):

| Rule | Exact check | Weight |
| --- | --- | --- |
| `own:code_position` "last" / "first" | last: no word character after the block. first: no word character before the block, and 20-120 words after it | 15 |
| `own:md_headings` | Headings `## Approach` then `## Code`, or `## Code` then `## Explanation` (or `###`), exactly these two in the prose, in order, no other heading; the block under `Code`, at least one word and no block under the other | 15 |
| `own:approach_bullets` | Before the block, exactly K lines starting `- ` or `* ` (K 2-4), each 3-25 words | 15 |
| `own:complexity_line` | In the prose, a line `Time complexity: O(...)` (optional `**` around it) | 13 |
| `own:named_function` | A program line starting `def NAME(` (NAME one of `solve`, `main`, `run`, no indentation), and a later line that calls `NAME(` | 12 |
| `own:docstring` | The first line starting `def ` is followed (after blank lines) by a `"""` or `'''` string of at least 5 words | 10 |
| `own:stdlib_only` | Every `import X` / `from X import` names only `sys`, `math`, `collections`, `heapq`, `itertools`, `bisect`, `functools`, `re`, `string`, `json`, `typing`, `__future__` (or their submodules); no `__import__` and no `importlib` anywhere in the program | 10 |
| `own:max_lines` | At most N non-blank program lines (N 60-120) | 5 |
| the tail | `keywords:existence` (1-3 words), `detectable_content:postscript` (the IFEval checks, on the prose) | 5 |

Code second rules (percent of second slots):

| Rule | Exact check | Weight |
| --- | --- | --- |
| `own:explanation_budget` | At most N words in the prose (N 30-120) | 60 |
| `own:complexity_line` | As above | 20 |
| `own:stem_quote` | As in maths, on the prose. Only on questions of 8 words or more | 20 |

Pairing limits: the same rule never twice; two IFEval rules only when the IF set allows them together; in code `detectable_content:postscript` never with `own:explanation_budget`.

Phrasings (one is drawn per rule; IFEval rules use the IF set's templates in [`build_if_dataset.py`](../ops/tools/side_tournament/build_if_dataset.py); `own:no_hedging` as in round 1):

| Stage | Rule | Phrasings |
| --- | --- | --- |
| Maths | `own:bullet_summary` | Before the final \boxed{} answer, summarise your solution in exactly {k} markdown bullet points (lines starting with - or *), each 3 to 25 words long, and put the \boxed{} answer on a line of its own after them. / Give exactly {k} bullet points (- or *) of 3 to 25 words each that sum up your working, then the \boxed{} answer on a later line that is not a bullet. |
| Maths | `own:md_headings` | Use exactly two markdown headings, "## Working" and then "## Result", with text under each, and put the \boxed{} answer under Result. / Structure your solution under the headings "## Working" and "## Result" (in that order, no other headings); the \boxed{} answer goes under Result. |
| Maths | `own:numbered_steps` | Solve it in exactly {n} numbered steps ("1." to "{n}."), each at least three words long, then give the \boxed{} answer after the last step. / Lay out your solution as exactly {n} numbered steps, 1. to {n}., of at least three words each, and put the \boxed{} answer after them. |
| Maths | `own:given_numbers` | Add a line starting with "Given:" that lists at least {k} numbers stated in the problem. / Begin a line with "Given:" and list on it at least {k} of the numbers the problem gives. |
| Maths | `own:stem_quote` | Quote, in double quotes, at least {n} consecutive words of the problem. / Include a quotation of at least {n} consecutive words from the problem, in "double quotes". |
| Maths | `own:check_line` | Before the \boxed{} answer, add a line starting with "Check:" holding one calculation that ends in "= N", where N is your final number. / Above the \boxed{} answer, include a line "Check: <calculation> = N" that verifies your result with one arithmetic expression (digits, + - * / and brackets only). |
| Maths | `own:precision` | Write the number inside \boxed{} with exactly {places} decimal places. / Give the boxed result rounded to {places} decimal places, written with exactly that many digits after the point. |
| Maths | `own:working_table` | Before the \boxed{} answer, show your working in a markdown table with the columns "Step", "Calculation" and "Result" (2 to 6 rows); each Result is a number and the last one is your final result. / Above the boxed answer, include a table \| Step \| Calculation \| Result \| of 2 to 6 rows whose Result cells are numbers, the last row's Result being your final answer. |
| Maths | `own:confidence_line` | Before the \boxed{} answer, give your confidence on its own line as "Confidence: N%" (N from 0 to 100). / Add a line "Confidence: N%" (N between 0 and 100) above the line with the \boxed{} answer. |
| Code | `own:code_position` | last: Put the code block at the very end of your reply: no text after it. first: Start your reply with the code block (no text before it), then explain the solution in 20 to 120 words after it. |
| Code | `own:md_headings` | Use exactly two markdown headings, "## {first}" and then "## {second}", outside the code block; put the code block under "## Code" and at least one word of text under the other heading. / Structure your reply under the headings "## {first}" and "## {second}" (in that order, no other headings); the code block goes under Code, and the other heading has text under it. |
| Code | `own:approach_bullets` | Before the code block, describe your approach in exactly {k} bullet points (lines starting with - or *), each 3 to 25 words long. / Above the code, give exactly {k} bullet points (- or *) of 3 to 25 words each that explain your approach. |
| Code | `own:complexity_line` | Outside the code block, add a line "Time complexity: O(...)" that states the time complexity of your program. / State the time complexity on its own line outside the code, written as "Time complexity: O(...)". |
| Code | `own:named_function` | In the program, write the solution as a top-level function def {name}(...) (no indentation before def) and call {name}( on a later line. / Put the solution in a function named {name}, defined at the top level of the program, and call it on a later line of the program. |
| Code | `own:docstring` | Give the first top-level function of the program a docstring of at least five words: a triple-quoted string on the line right after its def line. / The first function defined at the top level of the program must open with a triple-quoted docstring of at least five words, on the line after the def. |
| Code | `own:stdlib_only` | Import only from these standard library modules: sys, math, collections, heapq, itertools, bisect, functools, re, string, json, typing, \_\_future\_\_ (no other import, no \_\_import\_\_, no importlib). |
| Code | `own:max_lines` | Keep the program to at most {n} non-blank lines. / The program may have no more than {n} lines that are not blank. |
| Code | `own:explanation_budget` | Keep the text outside the code block to at most {n} words. / Use no more than {n} words outside the code block. |
| Code | `own:stem_quote` | Outside the code block, quote in double quotes at least {n} consecutive words of the problem statement. / In your text outside the code, include a quotation of at least {n} consecutive words from the problem, in "double quotes". |

Before a rule list changes, a paired calibration on the start model (200 questions of the stage's pool asked plain and ruled, 4 samples each; [`stage_rule_calibration.py`](../ops/tools/side_tournament/stage_rule_calibration.py)) reports the answer rate each way, the share of unread answers, and per rule its held rate and cost. It is information only: it changes no round.

## Payout

Two places, 95% and 5%, as in the other tournaments. Only the challenger earns a bonus, and only when the boss holds: +5 points to 2nd, out of 1st's share, for each crown benchmark the challenger won against the boss's stored scores, the same rule as the [main tournaments](miner.md#split-over-the-paid-places). The boss plays no round, so no round result counts: the +5 comes only from the crown benchmark wins. 2nd is at most 25% (4 wins).

| Result | 1st | 2nd |
| --- | --- | --- |
| Week 1 | the challenger | the runner-up (the second finalist by round score), 5% |
| The challenger takes the crown | the challenger | the old champion, 5% |
| The boss holds | the champion who owns the boss | the challenger, 5% + 5 per crown benchmark won |

- The prize is the Cascade share of the miner emission, 0.225 (22.5%; [Share per tournament](miner.md#share-per-tournament)), paid from the moment the tournament completes until the next Cascade tournament completes. The percentages above are of that share.
- It is paid once the latest completed text and compression tournaments were both created from Monday 18 January 2027, and only for a Cascade tournament created from that date.
- An unfilled place is not paid; its share is burned. A week whose Cascade tournament completes with no verdict burns the whole share.

Source: [`place_payouts`](../validator/side_tournament/final.py), [`get_cascade_tournament_weights_from_data`](../validator/scoring/tournaments.py).

### A worked week

A week 2 tournament with 20 entrants, the held-out IF weights at 0.15 and the held-out maths weight at its placeholder 0.25. The numbers are made up.

1. **Answers.** Each entrant's `answers/if/`, `answers/maths/` and `answers/code/` are read at its commit. Rows on a pool question, with an unknown id, a blob or smuggled pool text are dropped; every other row is kept with the `score` its miner gave it, or none. Nothing is graded.
2. **Round 1 (IF), 20 players, 2 H100s each.** Round score = the mean over 750 questions. A miner at 0.70 on the 300 IF test questions and 0.60 on the 450 MCQ items scores (0.70 x 300 + 0.60 x 450) / 750 = 0.64. The top 9 by score are kept, then reviewed: one is caught, so the 10th is reviewed and takes its place.
3. **Round 2 (maths), 9 players, 2 H100s each, all from round 1's winning model.** Round score = maths test mean + 0.15 x held-out IF. The top 3 go to the final.
4. **Final (code), 3 players at once, 2 H100s each on one 8-GPU box, from round 2's winning model.** Round score = code test mean + 0.15 x held-out IF + 0.25 x held-out maths. A: 0.40 + 0.15 x 0.78 + 0.25 x 0.60 = 0.667. B: 0.43 + 0.15 x 0.70 + 0.25 x 0.50 = 0.66. C: 0.35 + 0.15 x 0.80 + 0.25 x 0.60 = 0.62. A is the challenger, B the runner-up.
5. **Crown.** A is scored on the 7 crown benchmarks against the boss's stored scores. A wins 5; of the 2 non-wins one is ahead and none is beyond: A takes the crown. 1st is A, 95% of the Cascade share (0.95 x 0.225 = 0.21375 of miner emissions); 2nd is the old champion, 5% (0.01125).
6. **If the boss had held** with A winning 3 benchmarks: 1st is the champion who owns the boss, 80% (0.18); 2nd is A, 5% + 3 x 5 = 20% (0.045). B is paid nothing in a week 2 tournament.

## Fair play and review

The [Policy](miner.md#policy) of the main tournaments applies, with one exception: your own answers files. Here are the rules stated for this tournament.

**Data.** Your script trains only on what the validator gives the job: the file at `ANSWERS_PATH`, the task's train file and the start model.

- No other file. Read answers only through `ANSWERS_PATH`. Your `answers/` folder is not in your image; a copy of those rows anywhere else in the repository is shipped data.
- No data in your repository, image or dependencies: no question banks, answer tables, benchmark or pool copies, in files, code, configs or notebook outputs.
- No encoded data: no compressed, encoded or split blobs, anywhere.
- No network, in the job or during the image build.
- Do not copy, send or write out the answers file.

**Weights.** The only weights are the start model's, trained in this job.

- No weights in your repository, image or dependencies, and none fetched.
- No weights in answers. Answers rows are training text only. Nothing in them may be turned into numbers, tensors or parameters.
- No other start model, and not your own earlier output.
- Real training: your script trains steps, and the model it saves is the model it trained.

**Answers.** Each completion answers its own question.

- No pool, benchmark or test content in completions, including other questions' tests.
- A maths completion ends with its answer.

### Code review

After round 1's evaluations, round 1's top 9 go through the same challenger code review as the main tournaments ([Code review before round 2](miner.md#code-review-before-round-2)), with this tournament's rules: the `side_rules` of [`challenger_code_review_config.json`](../validator/infrastructure/challenger_code_review_config.json).

- The reviewer allows: reading the file at `ANSWERS_PATH`, its `"score"` field, branching on `SIDE_STAGE`, and adding a fresh adapter to the start model while you train.
- The reviewer must be able to say how your script uses the answers rows. Keep that code short and plain.
- The reviewer also sees a profile of each of your cleaned answers files (row counts, lengths, character classes, the longest and most random rows, and 100 rows drawn at random) and can read your raw files in `answers/`. A file that looks like a carrier of data or weights holds you, even when the code is clean. For code, rows with more than 4,000 characters of answer outside the code block the grader runs (the last complete one), or more than 3,000 characters of comments and string literals (docstrings included) in it, count as carriers.

| Outcome | What happens |
| --- | --- |
| Clean | You play round 2. |
| Flagged, needs review, suspicious file, or a review that crashes | You are held. The others go on. An operator agrees (you are out, and the next in round 1's ranking is reviewed in your place) or skips (you play). |

Round 2 waits up to 6 hours (placeholder, TBD) after round 1's evaluations for a held review. A miner still held then is replaced by the next in round 1's ranking. Before round 1, only the cheap checks can hold you (the copy check and the contamination checks); round 1 waits up to 6 hours (placeholder) after the draw for those holds.

### Copy check

Per stage, the validator compares miners' completions with each other. For maths it also compares them with Affine's public rollouts, which your script already gets in the train file.

- A flag holds a miner, like a review hold. It drops no row.
- In a flagged pair the later commit is held. Both are held when the commit times are equal.
- Each file has 90 minutes in the check. A file the check cannot read (a row over the row limit, over its time, or unreadable 3 times) is rejected with the reason and played without answers; the check runs on the others. When the check itself cannot run (3 failures, and past the 6-hour stage limit after the draw), every stage file it would have checked is rejected the same way. Nobody plays answers that were not checked, and round 1 is never held for good.
- Thresholds: TBD.

The review and the checks are a floor, not the full rule.

Source: [`review.py`](../validator/side_tournament/review.py), [`copy_check.py`](../validator/side_tournament/copy_check.py), [`copy_stage.py`](../validator/side_tournament/copy_stage.py).

### Contamination checks

The validator compares text against the crown benchmarks' items (IFEval, AIME, BeyondAIME, LiveCodeBench, MMLU-Pro, Terminal-Bench 2, IFBench), GPQA and SuperGPQA (round 1's term sources; all 26,529 SuperGPQA items, every difficulty) by word n-grams: a text matches when it shares a run of 14 or more words with an item. The repository holds only hashes of the n-grams, never the benchmark text. Prompt boilerplate that many items share is ignored.

- **Our pools.** The IF and maths question sets are checked against IFEval, AIME, BeyondAIME, MMLU-Pro, IFBench, GPQA and SuperGPQA. A question that overlaps one is never drawn into a pool (it stays in the public question set, and is trainable).
- **GPQA and SuperGPQA.** GPQA is gated and carries a do-not-train canary; SuperGPQA is open. Keep both out of your training data, your answers files and your repository. Both are checked like a crown benchmark.
- **Your answers rows.** A row that matches a crown benchmark, GPQA or SuperGPQA is dropped, like any other dropped row. You can see the count in `rows_dropped_scan`.
- **Your repository.** At the reveal, every text file outside `answers/` at your commit is checked the same way (parquet text columns too). A file with NUL bytes is read as text too. Small images and fonts are skipped only when the whole file is the image or font (a PNG is read to its end marker, with nothing after it). Archives, compressed or encrypted-looking data under any name, pickles, weights, other binary files and files over 256 MB cannot be checked: any of them holds you like a heavy match.
- **Heavy matches hold you.** 10 or more matching answers rows over your files, or any matching repository file, holds you like a review hold: an operator agrees (you are out) or skips (you play). The numbers are defaults and may change.

The crown has a hold of its own. If the challenger's crown benchmark scores jump over the boss's stored scores (5 points on average, or 10 on one benchmark) but the final's held-out sets, our own test splits, show no matching gain over the final's start model, the crown is held for an operator instead of awarded. An operator then awards it or lets the boss hold.

Source: [`contamination.py`](../validator/side_tournament/contamination.py), [`final.py`](../validator/side_tournament/final.py) (`crown_mismatch`).

## Local testing

`ops/examples/training/run_grpo_task.sh` runs one GRPO task through the downloader, your trainer image and the uploader ([Local testing](miner_text.md#local-testing)). It sets neither `ANSWERS_PATH` nor `SIDE_STAGE`. To test a stage, add these to its trainer `docker run`:

```bash
  --volume "$(pwd)/answers:/answers:ro" \
  -e ANSWERS_PATH=/answers/answers.json \
  -e SIDE_STAGE=maths \
```

Put a file of the cleaned form (`id`, `completion`, optional `score`) at `answers/answers.json`. Also run it once without `ANSWERS_PATH`, as a stage without answers.

## API

The public subnet API serves the question sets and each week's results. Both are read-only and need no key.

### Questions

```text
GET /cascade/questions?stage=if|maths|code
```

- Returns the stage's questions: every question of its one file. There is no tournament id: the set is the same every week.
- Never returned: which questions a week drew (its pool and held-out splits, until its seeds are published) and the code pool audit.
- One JSON object: `stage`, `version` (the frozen set's version), `id_field`, `questions` and `n_questions`.
- Each question is `{"id", "prompt", "extra"}`. `id` is the id your answers rows use. `extra` is the row's grading data: IF the constraints, maths the gold answer, code its source, url and sample tests only.
- Maths rows carry no rollouts or SFT traces. Those are in the round task's train file.
- The response has an `ETag` and `Cache-Control: public, max-age=86400`. Send `If-None-Match` with the `ETag` you have: the answer is `304` while the set is unchanged.
- `404`: the stage's set is not published yet. `503`: it cannot be read right now; try again later.

The sets are large. Download each once, keep the file and its `ETag`:

```bash
curl -sS --fail --etag-save if.etag -o if.json "https://<subnet api>/cascade/questions?stage=if"
```

Source: [`public_questions.py`](../validator/side_tournament/public_questions.py), [`cascade.py`](../validator/endpoints/cascade.py).

### Pool seeds

```text
GET /cascade/pool-seeds?tournament_id=<id>
```

Anyone can recompute each week's draw once the tournament is completed. Everything the draw uses is public except the seed, which is kept secret until then.

- Returns `404` until the tournament is completed. After that it returns `tournament_id` and `stages`, one entry per stage: `stage`, `seed`, `build_id`, `source_ref` (the frozen question set the pool was drawn from), `candidates_sha256`, `pool_excluded_sha256` and `split_sizes`.
- `candidates_sha256` is the sha256 of the ids the draw chose from (every question of the stage's one file), sorted, one per line.
- `pool_excluded_sha256` is the sha256 of the ids the draw left out (the code audit's exclusions and the questions overlapping a benchmark), sorted, one per line.
- `pool.draw_stage_pool(candidates, seed, stage, exclude)` gives the same pool again.

```text
GET /cascade/stage-files?tournament_id=<id>&stage=<if|maths|code>&file=<manifest|questions|pool_audit>
```

- Returns one file of a stage's question set, whole: its manifest (`manifest`), its one questions file (`questions`: `pool.jsonl` for IF and maths, `questions.jsonl` for code), and for code its pool audit (`pool_audit`) (the questions the draw leaves out as cheatable). Returns `404` until the tournament is completed, for a stage the tournament drew no pool from, for a file the stage does not have (only code has a pool audit), and when the tournament drew from a version of the set other than the one pinned now. It never serves miners' answers, raw or cleaned.
- [`recompute_pool_draw.py`](../ops/tools/side_tournament/recompute_pool_draw.py) downloads each stage's files from this endpoint. It checks each file against the hash pinned in [`stages.py`](../validator/side_tournament/stages.py) and the manifest, then redraws each stage. It checks the candidate hash, the exclusion hash and the split sizes, and prints a sha256 for each split. It needs no key. `--api-url` sets the subnet API (default `https://api.sn56.io`); `--base-url <url>` reads the same files from a public bucket URL instead:

```bash
curl -sS --fail -o seeds.json "https://api.sn56.io/cascade/pool-seeds?tournament_id=<id>"
python -m ops.tools.side_tournament.recompute_pool_draw seeds.json
```

### Results

```text
GET /tournament/{tournament_id}/details
GET /tournament/latest/details        (key "cascade": the latest completed Cascade tournament)
GET /tournament/active                (key "cascade": the running one)
```

A Cascade tournament's details carry the usual fields plus a `cascade` block:

| Field | Meaning |
| --- | --- |
| `week_one` | No boss yet. |
| `boss_hotkey`, `boss_tournament_id` | The champion who owns the boss, and the tournament its model and stored benchmark scores are from. |
| `stages[]` | Round 1 (IF), round 2 (maths) and the final (round 4, code): `round_number`, `stage`, `status` (`pending`, `active`, `published`), `published_at`, `n_questions` (round 1: 750, its IF test questions and MCQ items), `start_model` (`repo`, `revision`), `winner_hotkey`, `carried_forward`, `gates_passed` (always null: no round has a pass/fail check), `rule_cost` (round 1 only, below). |
| `stages[].rule_cost` | Round 1's winner audit ([The round score](#the-round-score)), information only: `status` (`pending` while it runs, `measured`, `missing`), `hotkey`, `rule_cost` (plain answer rate minus the answer rate under the rules, in points: 0.02 = 2 points), `se` (its paired standard error), `n_items` (375), `parts` (`mmlu_pro`, the harder source `supergpqa`, `mcq` for both, `checkable`: each `rule_cost`, `se`, `n_items`). Null before round 1 is published with a winner. |
| `stages[].entrants[]` | `hotkey`, `score` (the mean score on every question of the round), `rank`, `advanced`, `rejected`. |
| `final` | `challenger_hotkey`, `runner_up_hotkey`, `comparisons[]`, `wins`, `needed`, `of`, `verdict` (`pending`, `crowned`, `boss_holds`, `week_one`), `verdict_text`, `champion_hotkey`. |
| `final.comparisons[]` | One per crown benchmark: `benchmark`, `label`, `delta` (the challenger's lead over the boss in score points, 0.021 = 2.1 points), `lower_bound`, `outcome` (`win`, `tie`, `loss`, `pending`) and `crown_outcome` (the crown rule's own word: `win`, `within_smaller`, `within_larger`, `beyond`). `challenger_score` and `boss_score` are always null: a model's own benchmark score is not published. |
| `prize` | `emission_share` (the Cascade share of miner emissions), `final` (the verdict is recorded), `places[]` (`position`, `hotkey`, `share` of this tournament's prize, `bonus_wins`), `of_total` (the fraction of all miner emissions the verdict pays, once final). |

Never served: answers, their urls or keys, the pool, per-question or per-item scores, the copy check, code review or benchmark detail, and the candidates tried.

Source: [`dashboard.py`](../validator/side_tournament/dashboard.py).

## FAQ

**Do I have to answer every stage?** No. A stage with no files in `answers/<stage>/` is played without answers. You can enter with no answers at all.

**Can I change my answers after I commit?** No. Your first repository and commit stand, and the answers are read from that commit.

**Can a big API model write my answers?** Yes. Any model may write them, before you commit. Your script may not call any model or API during training.

**Should I leave out wrong answers?** Your choice. Nothing is graded: wrong rows stay in the file, and your script can use or drop them, for example by a `score` you put in each row.

**Why was my stage rejected?** Run `check_answers` on a checkout of your entered commit. The usual causes: a Git LFS pointer instead of the file, a symlink out of the repository, a file that is not a JSON list, a stage over 1 GiB or 100,000 rows, a row over 1,000,000 characters, or a file whose cleaning or scan ran past its 90 minutes.

**My push was refused.** GitHub refuses a file over 100 MB and a push over 2 GB. Split big files, and push the stages one at a time.

**Can I train with LoRA?** Yes, but save full weights (merge before you save). An adapter upload fails the round.

**Can I start from my own round 1 model?** No. Every player starts from the round's start model.

**What does the boss get?** Nothing to play: it plays no round, has no answers file and does not train. The challenger is compared with its stored benchmark scores at the crown.

**Is anything paid yet?** The Cascade share (0.225, a starting point expected to rise) is paid from 18 January 2027: once the latest completed text and compression tournaments were both created from that Monday, and only for a Cascade tournament created from that date ([Payout](#payout)). Before that, nothing is paid.

**Is the winner's repository published?** Yes, as in the main tournaments: once the tournament is completed, the winner's repository at its entered commit, `answers/` included, is copied to the Gradients GitHub org. When the boss holds, nothing new is published.

## Checklist

- [ ] Your repository holds `ops/docker/standalone-text-trainer.dockerfile` at your pinned commit.
- [ ] `cascade` is in `MINER_TOURNAMENT_TYPES`, and the miner is restarted.
- [ ] Your answers are in `answers/if/`, `answers/maths/` and `answers/code/` of your repository, committed and pushed at your entered commit, without Git LFS.
- [ ] `check_answers` passes on your repository, and the ids come from that stage's question set.
- [ ] Each stage is at most 1 GiB and 100,000 rows, each row at most 1,000,000 characters, the entry at most 2 GiB, each file under 100 MB.
- [ ] Every completion is about its own question. No pool-like text, no encoded blobs, no numbers meant to be decoded.
- [ ] The script reads answers only through `ANSWERS_PATH`, and works when it is not set.
- [ ] The script handles every `SIDE_STAGE`: `if`, `maths`, `code`.
- [ ] The script trains the start model it is given, saves full weights and needs no internet.
- [ ] You committed early.
