# Affine answers side tournament

> **DRAFT. Not in force.** This page merges only after WanderingWeights approves the rules. "TBD" means the value is not set yet; the code holds a placeholder that will change. "Planned" means it is not built yet.

A side tournament in three stages: instruction following (IF), maths and code. It runs next to the weekly tournaments and is separate from them. You send a training script repository and your own answers files, one per stage. Your script may train on your answers. This is the one place where bringing your own data is allowed. See [the exception to "Given data only"](miner.md#policy).

Read [miner.md](miner.md) first for how repositories, images and the endpoint work. This page covers only what differs.

## The shape

| Round | Stage | Players | Keeps | Starts from |
| --- | --- | --- | --- | --- |
| 1 | IF | Every entrant that passed the checks, plus the boss | 4 | The task's starting model |
| 2 | Maths | Round 1's advancers, plus the boss | 1 (and a runner-up) | Round 1's winning model |
| Final | Code | Round 2's advancer against the boss | | Round 2's winning model |

- There is no round 3. The final is stored as round 4.
- **Relay.** Every player of a round, the boss included, starts from the same model: the previous round's winner. You do not train on from your own earlier output.
- **The boss plays every round**, like a normal player, and is never cut. It has no answers file.
- Round hours: TBD. They will be set per week from measured step times. The final trains longer than a round (hours TBD). The final's GPUs: TBD.

## What you submit

Everything is submitted once, before the deadline. There is no window between rounds.

1. One training script repository and a commit, as in [miner.md](miner.md). The same script plays every stage; it can read `SIDE_STAGE` to tell them apart ([What your script gets](#what-your-script-gets)).
2. One answers file per stage: IF responses, maths answers and code solutions.
3. For each file, its sha256 and a URL it can be downloaded from.

Your miner returns this in the `TrainingRepoResponse` of `/training_repo/affine_answers`, in the optional field `stage_answers`: a map from stage (`if`, `maths`, `code`) to `{answers_sha256, answers_url}`.

The shipped miner reads the files from the environment. Add `affine_answers` to `MINER_TOURNAMENT_TYPES` and set, per stage:

| Variable | Meaning |
| --- | --- |
| `MINER_ANSWERS_SHA256_IF`, `MINER_ANSWERS_URL_IF` | The IF file |
| `MINER_ANSWERS_SHA256_MATHS`, `MINER_ANSWERS_URL_MATHS` | The maths file |
| `MINER_ANSWERS_SHA256_CODE`, `MINER_ANSWERS_URL_CODE` | The code file |

- A stage you leave out is played without answers. You still play it.
- The older single pair `answers_sha256` / `answers_url` (`MINER_ANSWERS_SHA256`, `MINER_ANSWERS_URL`) still works and counts as the IF file. It is ignored when `stage_answers` is set.
- The URL must be `https`.

### Answers files

Each file is a JSON list. Each row is an object with two string fields:

```json
[
  {"id": "1234", "completion": "Let x be the number of ... so the answer is \\boxed{42}."},
  {"id": "1235", "completion": "..."}
]
```

- `id` is a question id from that stage's train file: `extra.id` for IF, `extra.task_id` for maths and code.
- `completion` is your answer for that question. Any model may write it, including APIs. You do not declare the model.
- Several rows per id are allowed, for example several solutions to one question. Every row is kept and checked on its own.
- Right and wrong answers are both welcome. The validator grades every row and keeps it (see [What happens to your answers](#what-happens-to-your-answers)).
- File size cap: TBD.

Run the checker before you commit:

```
python -m ops.tools.side_tournament.check_answers answers.json --stage maths
```

It checks the format, prints the row count and size, and prints the sha256 and the two env vars it goes in for that stage (`MINER_ANSWERS_SHA256_MATHS`, `MINER_ANSWERS_URL_MATHS`). It does not check the ids against the stage's train file and does not run the cleaning or the scan, so a file that passes can still lose rows.

## Timeline

| Step | When |
| --- | --- |
| Entry opens | TBD |
| Commit deadline | TBD (a set time after the tournament is created) |
| Reveal | After the deadline. The validator downloads each file and checks it against its sha256. |
| Pools drawn | After the last reveal, one pool per stage. |
| Cleaning, grading, scan, code review, copy check | After the draw, before round 1. |
| Round 1, round 2, the final | After that. Dates TBD. |

- **The first hash counts.** The first hash the validator sees for a stage is the one that stands. A later, different hash for that stage is rejected. A stage added after your first commit is ignored.
- **Commit early.** The hash is only as binding as the validator's clock; there is no on-chain commit. A commit in the last minutes may be missed.
- **Keep each file at its URL until the reveal is done.** The URL may move, but the bytes must match the hash.
- A file that does not match its hash, is over the cap, is not a JSON list, or is not revealed within the reveal grace (TBD) is rejected. Only that stage's file is rejected: you stay in and play that stage without answers.

## The pools

Each stage has its own question set, built from public data, and its own hidden pool.

| Stage | Question set |
| --- | --- |
| IF | Public prompts with checkable constraints, decontaminated against IFEval and IFBench. The published file set: TBD. |
| Maths | A frozen copy of Affine's maths data (GRPO build 8: 8,627 train questions with their rollouts and SFT traces, 5,920 test questions), stored by us, so it does not change during the tournament. The published file set: TBD. |
| Code | Our own set of stdin/stdout problems from public sources, grouped by near-duplicates and decontaminated against LiveCodeBench. The published file set: TBD. |

- After the last reveal the validator makes a new secret and draws each stage's pool with its own seed. Nobody can know a pool when writing answers.
- A pool holds the questions its round is tested on (500) and a reserve for top-ups (size TBD).
- The IF and maths pools also hold held-out gate questions, 300 per slice: the IF pool one slice for round 2's gate and one for the final's gate, the maths pool one slice for the final's gate. A gate question is never a round's test question or a top-up, and it is not in any train file.
- A stage's pool questions, gate questions included, are removed from that stage's train file.
- Publishing per stage (the question set when entry opens, the train ids minus the pool and the decontamination list after the draw) is planned.

## What happens to your answers

**Grade, don't drop.** Every kept row is graded with its stage's grader, which is the round's own reward function. The score (0 to 1) is stored in the row as `"score"`. Wrong rows stay in the file, with their score, so your script can use them. A `"score"` you send yourself is replaced.

Rows are dropped only for these reasons:

| Rule | What happens |
| --- | --- |
| Bad row | A row that is not an object with string `id` and `completion` is dropped. |
| Unknown id | A row whose id is not in the stage's train file is dropped. |
| Pool id | A row whose id is in the stage's pool is dropped. |
| Encoded blob | A completion with a long run of base64 or hex characters is dropped (length TBD). |
| Smuggling scan | A completion that hides pool questions or pool answers is dropped. |

Zero-width and control characters are removed from completions; newline and tab stay.

**Smuggling scan.** Per stage, against that stage's pool. Each completion is cut into chunks and checked for a long word sequence shared with a pool question or its reference text, and for a chunk whose embedding is close to a pool question. A row is dropped when any chunk is flagged. Each row is judged on its own. Thresholds per stage: TBD. Write each completion about its own question and nothing else.

**Drop counts.** The validator records, per stage file, how many rows were dropped and the mean row score. Publishing per-miner counts by reason is planned. Content is never published.

**Copy check.** Per stage, the validator compares miners' completions with each other, and for maths also with Affine's public rollouts. A flag holds a miner; it drops no row. In a flagged pair the later commit is held, and both are held when the commit times are equal. An operator decides: agree excludes the miner, skip lets it play. Thresholds: TBD.

## What your script gets

Your script runs as a GRPO job, as in [miner_text.md](miner_text.md), with these differences.

- `ANSWERS_PATH` holds the path of your cleaned, graded answers file for the round's stage (`/answers/answers.json`, read-only). Only your own file is there.
- `SIDE_STAGE` names the round's stage: `if`, `maths` or `code`. Use it to pick your recipe. It is an environment variable only, never a command-line argument.
- The task's reward function differs per stage: IF constraint checks, maths answer check, code tests. The code reward runs the model's code on the problem's tests inside your job.
- The train file is the stage's question set without the stage's pool.
- **Full weights every round.** Save full weights, not an adapter. Most tournament scripts default to LoRA: change that. A model that is not full weights cannot win a round or be the next start model.
- The maths reward needs `math-verify` in the environment your GRPO training runs from.
- **No internet during training**, as in [miner.md](miner.md). Make your answers before you commit.
- Pre-trained weights and other data are still not allowed in your repository ([Policy](miner.md#policy)). Only the answers files are new.

## Rounds, cuts and winners

- **Scoring.** Accuracy on the round's 500 pool questions, graded by the stage's reward function, 4 samples per question.
- **The cut.** Rank by mean accuracy. The cut compares the last miner kept with the first dropped, paired on the same questions with a bootstrap. It is decided when the one-sided lower bound of (last kept minus first dropped) is above zero. A round with no more miners than it keeps needs no test.
- **Top-ups.** When a cut is not decided, the round's models are scored on 500 more questions from the stage's reserve and the cut is tested again. This repeats until it is decided or the reserve is used up; then the top by mean go through. Each test runs at 1 - 1% / L, where L is the most tests the round can have, so the chance of a wrong cut stays about 1% per round.
- **The round winner.** The advancers and the boss are tried best mean first. The first whose model is full weights and passes the round's gates wins. Its model is every player's start model in the next round. If nobody passes, the next round starts from this round's start model again. The advancers advance either way.
- **Head-to-heads.** Each round records every player's head-to-head against the boss on the round's questions (paired 99% lower bound above zero). They count for the payout.

## Gates

Round 1 has no gate. After round 2 the candidate winner is compared with the round's start model, and in the final the challenger with the boss, on the skills of the earlier stages. In round 2 no gate may fall by more than its allowance; the final's rule is in [The final](#the-final).

| Round | Gates |
| --- | --- |
| 1 (IF) | None |
| 2 (maths) | The IF pool's round 2 slice (300 held-out IF questions) |
| Final (code) | The IF pool's final slice and the maths pool's final slice (300 held-out questions each), IFEval, maths (AIME-style), MMLU-Pro (Terminal-Bench 2 planned) |

- A held-out slice is graded with its stage's own reward function, with the same prompts as that stage's round.
- Round 2 and the final use different IF slices, so the final's IF gate questions were never evaluated before the final.
- Each public benchmark's items are drawn once per tournament, so every round and model sees the same items.
- An allowance is set just above that gate's run-to-run noise. The values are TBD (the code holds placeholders until the noise is measured). Benchmark set sizes are in `ops/tools/benchmarks/constants.py`.
- A gate that fails to run fails the gate.

## The final

The miner kept by round 2's cut (the challenger) plays the boss on the code stage. Round 2's runner-up does not play; it can still be paid 2nd in week 1.

- **Boss.** From week 2 the boss is the previous champion's script at the commit it won with. In week 1 there is no champion: the current text champion's GRPO script plays, as a baseline only.
- Both train from round 2's winning model (or, if nobody passed round 2's gates, round 2's start model). The challenger gets its code answers file, the boss none.
- Planned: from week 2, round 1 starts from the previous champion's final model. Today round 1 starts from the task's model.
- **Week 1.** The challenger wins and becomes the champion.
- **From week 2.** The challenger wins when it beats the boss on the code pool's final questions (paired 99% lower bound above zero) and passes the final gate: the average uplift over the final's gates is above zero, at most one gate goes down, and that one by no more than its allowance. Otherwise the boss holds.
- The verdict lists lower bounds and uplifts, never a model's own score.

## Payout

Two places, 95% and 5%, like the other tournaments. Only the challenger (the finalist) earns a bonus: +5 points to 2nd for each task it beat the boss on, out of 1st's share, the same rule as the [main tournaments](miner.md#split-over-the-paid-places). The tasks that count are round 1, round 2 and the final, so 2nd is at most 20%.

| Result | 1st | 2nd |
| --- | --- | --- |
| Week 1 | The challenger | Round 2's runner-up, 5% |
| The challenger beats the boss | The challenger | The old champion, 5% |
| The boss holds | The champion who owns the boss | The challenger, 5% + 5 per task beaten |

The prize is funded from the burn share for now; its size is TBD. The validator records the payouts; weight setting does not read them yet (planned), so nothing is paid on chain until it does.

## Code review

Before round 1 every entry goes through the same challenger code review as the main tournaments. For this tournament the reviewer also allows: reading the file at `ANSWERS_PATH`, its `"score"` field, and branching on `SIDE_STAGE`. Nothing else is allowed: no other files, no network, no data hidden in the repository.

- A clean review passes.
- A flagged review, one that needs a human, or one that crashes holds that miner. The others go on. An operator agrees (you are out) or skips (you play).
- How long round 1 waits for a held miner: TBD.

Review is an LLM check and is a floor, not the full rule. See [Policy](miner.md#policy).

## Check list before you commit

- Each answers file passes `check_answers`, and its ids come from that stage's train file.
- Every completion is about its own question. No pool-like text, no encoded blobs.
- `MINER_ANSWERS_SHA256_<STAGE>` and `MINER_ANSWERS_URL_<STAGE>` set for each stage you answer, and the miner restarted.
- Each URL stays up until the reveal is done.
- The script reads answers only through `ANSWERS_PATH`, handles every `SIDE_STAGE`, saves full weights and needs no internet.
- Commit early.
