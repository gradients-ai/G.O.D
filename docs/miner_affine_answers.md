# Affine answers side tournament

> **DRAFT. Not in force.** This page merges only after WanderingWeights approves the rules. Every rule marked **OPEN** is undecided. A number marked "(proposed, not final)" is the current default for a decision still open. "TBD" means no value exists yet.

A side tournament for the Affine maths GRPO task. It runs next to the three weekly tournaments and is separate from them. You send two things: a training script repository, and your own answers file. Your script may train on your answers. This is the one place where bringing your own data is allowed. See [the exception to "Given data only"](miner.md#policy).

Read [miner.md](miner.md) first for how repositories, images and the endpoint work. This page covers only what differs.

## What you submit

1. A training script repository and a commit, as in [miner.md](miner.md). The code review before round 1 reads it ([Code review](#code-review)).
2. An answers file: a JSON list of your own completions to Affine training questions.
3. The sha256 of the answers file, and a URL the file can be downloaded from.

Your miner returns all of this in the `TrainingRepoResponse` of the `/training_repo/affine_answers` endpoint. Two new optional fields carry the answers:

| Field | Meaning |
| --- | --- |
| `answers_sha256` | Hex sha256 of the answers file bytes. This is your commit. |
| `answers_url` | Where the file can be downloaded after the deadline. |

The shipped miner reads them from the environment: set `MINER_ANSWERS_SHA256` and `MINER_ANSWERS_URL`, and add `affine_answers` to `MINER_TOURNAMENT_TYPES`. Old miners and other tournaments ignore both fields.

### Answers JSON

A JSON list. Each row is an object with two string fields:

```json
[
  {"id": "1234", "completion": "Let x be the number of ... so the answer is \\boxed{42}."},
  {"id": "1235", "completion": "..."}
]
```

- `id` is the question id from the train file's `extra.task_id`.
- `completion` is your answer text for that question. Any model may write it, including APIs. You do not declare the model, since the validator cannot check it (**OPEN**, D2).
- Several rows per id are allowed, for example several solutions to one question. Every row is kept and checked on its own. The only cap is the file size.
- File size cap: 500 MB (proposed, not final).
- Use only ids from the Affine train data. Rows with unknown ids are dropped.

Run the checker before you commit:

```
python -m ops.tools.side_tournament.check_answers answers.json
```

It prints the row count and the byte size, lists format problems (up to 20), and prints the `sha256` to put in `MINER_ANSWERS_SHA256`. It exits with 1 if the file is unusable or has problems. The checker does not run the cleaning rules or the scan below, so a file that passes can still lose rows.

## Timeline

| Step | When |
| --- | --- |
| Entry opens | TBD |
| Commit deadline | 72 hours after the tournament is created (proposed, not final) |
| Reveal | After the deadline. The validator downloads your file from `answers_url` and checks it against your sha256. |
| Hidden pool drawn | After the reveal, so nobody can know the pool when they write answers. |
| Cleaning, scan, code review | After the draw, before round 1. |
| Rounds 1 to 3, then the final | After that. Dates TBD. |

- **Commit before the deadline.** The first hash the validator sees for your hotkey is the one that counts. A later, different hash is rejected.
- **Commit early.** The hash is only as binding as the validator's own clock, and there is no on-chain commit. A commit in the last few minutes may be missed. Do not plan to answer in the last hour.
- **Keep the file at the URL until the reveal is done.** The URL itself is not committed and may move, but the bytes must match the hash.
- **Reveal grace.** A miner whose file is not revealed 12 hours after the deadline is out (proposed, not final).
- A file that does not match its hash, is over the size cap, or is not a JSON list is rejected, with a reason.

The pool is drawn after the reveal. Pool membership is public once drawn, but you cannot know it when you write answers.

## The hidden pool

After the reveal the validator draws 5,000 questions (proposed, not final) from the Affine data with a seed that did not exist before. It splits them as:

| Split | Questions | Use |
| --- | --- | --- |
| r1 | 500 (proposed, not final) | Round 1 test set |
| r2 | 500 (proposed, not final) | Round 2 test set |
| r3 | 500 (proposed, not final) | Round 3 test set |
| final | 2,000 (proposed, not final) | The final against the boss |
| spare | the rest | Reserve |

Which source the 5,000 come from (train data, the test pool, or both) is **OPEN** (D1).

## What is dropped from your answers

The validator cleans your file before your script sees it. Rows are dropped, never edited, apart from the character strip.

| Rule | What happens |
| --- | --- |
| Bad row | A row that is not an object with string `id` and `completion` is dropped. |
| Pool ids | Any row whose id is in the drawn 5,000 is dropped. |
| Unknown ids | Any row whose id is not in the train file is dropped. |
| Hidden characters | Zero-width and control characters are removed from completions. Newline and tab stay. |
| Encoded blobs | A completion with a run of 200 or more base64 or hex characters is dropped (proposed, not final). |
| Smuggling scan | See below. |

**Smuggling scan.** The scan looks for pool questions or pool answers hidden in a completion that is about some other question. Each row is judged on its own: a dropped row never takes your other rows for the same id with it. It cuts each completion into chunks of about 512 tokens and checks two things:

- A 13-word sequence (13-gram) that also appears in a pool question or its gold answer (proposed, not final).
- A chunk whose embedding is close to a pool question. The threshold is TBD (a placeholder of 0.85 is in the code; it will be set so that at most 1% of honest paraphrases are dropped, **OPEN**, D5).

A row is dropped when any chunk is flagged. Write each completion about its own question and nothing else.

**Drop counts (planned, OPEN).** The validator records how many of your rows were dropped. Publishing per-miner counts by reason (invalid, pool, unknown id, blob, scan) is planned but not built yet. Content would never be published, only counts.

**Copy check.** The validator also compares miners' completions to each other and to Affine's public rollouts. A pair or a miner with too much overlap is flagged, not dropped. The check runs once per tournament, after the scan and the code review and before round 1. The earliest commit wins: in a flagged pair the later commit is held, and both are held when the commit times are equal. A miner whose completions copy the public rollouts is held too. A held miner sits out round 1 like a miner held in code review, and an operator is told and decides: agree excludes the miner, skip lets it play. When you give several rows for one id, every row is compared and the best-matching pair of rows counts. The overlap thresholds are in `validator/side_tournament/copy_check.py` (a pair is flagged above 30% near-copy ids, proposed, not final).

## What your script gets

Your script runs as in [miner_text.md](miner_text.md) on the Affine GRPO task, with these differences.

- The cleaned answers file is placed at `/answers/answers.json`. The environment variable `ANSWERS_PATH` holds the path. Read the path from the variable. The mount is read-only and holds only your own file. No other miner's file is visible to your job.
- The environment variable `SIDE_STAGE` names the round's cascade stage: `if`, `maths` or `code`. Use it to pick the stage's training recipe. It is an environment variable only, never a command-line argument.
- The train file has the 5,000 pool questions removed. You cannot train on a pool question through either file.
- The answers file is extra data next to the train file. Use it any way you like: SFT, filtering, curriculum, reward design.
- **No internet during training.** The container has an internal network with no internet, as in [miner.md](miner.md). You cannot call an API from the job. Make answers before you commit, not in the job.
- Pre-trained weights and other data are still not allowed in your repository ([Policy](miner.md#policy)). Only the answers file is new.
- Read the file only through `ANSWERS_PATH`. The code review allows that file and no other new data source ([Code review](#code-review)).

## Rounds and advancement

| Round | Training | Starts from | Tested on |
| --- | --- | --- | --- |
| 1 | 2 hours, GRPO (proposed, not final) | The task's starting model | r1 |
| 2 | 2 hours (proposed, not final) | Your round 1 output | r2 |
| 3 | 2 hours (proposed, not final) | Your round 2 output | r3 |
| Final | 4 hours (proposed, not final), 8xH100 | Your round 3 output | final (2,000 questions) |

- Scoring is the accuracy of the model on the test questions, 4 samples per question (proposed, not final).
- **Full weights from round 2.** Your model after each round must be full weights. No adapters. A model that is not full weights is left out of the next round. The proposal is full weights every round (**OPEN**, D10).
- **Who advances.** The field is cut to 8 after round 1, to 4 after round 2 and to 1 after round 3. Round 3's winner plays the final; the second by mean is recorded as runner-up. Rank by mean accuracy.
- **When the cut is decided.** The validator compares the last miner kept with the first miner dropped. The comparison is paired over the same questions, with a bootstrap, and has no dead zone and no point floor. The cut is decided when the one-sided lower bound of (last kept minus first dropped) is above zero.
- **More questions when it is not.** If the cut is not decided, the same round's trained models are scored on 500 more pool questions that were never scored in this tournament. The cut is then tested again on all of that round's questions so far. This repeats until the cut is decided or the reserve is used up. Then the top by mean go through anyway.
- **The reserve.** It is the spare split (1,500 questions), handed out in a fixed order. The final split is kept for the final.
- **The test level.** One round can be tested several times, so each test is stricter than 99%. Each test runs at 1 - 1% / L, where L is the most tests that round can have (its own questions plus one test per 500 reserve questions still unused when the round starts). So the chance of a wrong cut stays about 1% per round.
- If a round has no more miners than it keeps, everyone advances with no test. A round 3 with one miner: that miner wins.

## The final

The round 3 winner plays a boss. The round 3 runner-up does not play the final; it can still be paid 2nd (see Payout).

- **Boss.** From the second edition the boss is the previous edition's champion: that miner's script at the commit it won with. It gets no answers file and trains under the same rules, from the original base model. If the boss holds, it stays the champion and is the boss again next time.
- **First edition.** There is no champion yet, so nobody has to beat a boss. The current text champion's GRPO script is still trained and evaluated, only to record a baseline. The round 3 winner wins and becomes the boss of the next edition.
- **Questions.** The round 3 winner and the boss are evaluated on the 2,000 final questions. The winner beats the boss when the paired 99% lower bound of (winner minus boss) is above zero.
- **Benchmark gate.** From the second edition, a winner that beats the boss on the questions is also compared with the boss on four benchmarks. The uplift on a benchmark is the winner's score minus the boss's score. The gate passes when all three hold:
  1. the average uplift over the four benchmarks is above zero;
  2. at most one benchmark goes down (has an uplift below zero);
  3. that one goes down by no more than its allowance.

  A benchmark that fails to run fails the gate. Running the benchmarks is not built yet (planned: a Runpod pod through the remote eval launch). Until it is, a final that reaches the gate waits for an operator.

| Benchmark | Size | Allowance |
| --- | --- | --- |
| Terminal-Bench 2 (TB2) | 30 tasks, 5 runs each | 4.5 points (worked out from the published run-to-run spread, not yet measured on this setup) |
| Maths (AIME-style) | 60 problems, 16 samples each | 2 points (placeholder, noise not yet measured) |
| LiveCodeBench | 100 problems, newest window | 2 points (placeholder, noise not yet measured) |
| IFEval | 300 prompts | 2 points (placeholder, noise not yet measured) |

An allowance is set just above that benchmark's run-to-run noise. All sizes are (proposed, not final). The IFEval benchmark may be swapped for IFBench. The values are in `ops/tools/benchmarks/constants.py`.

From the second edition the round 3 winner wins when it beats the boss on the questions and passes the benchmark gate. Otherwise the boss holds. The verdict lists the lower bound and the uplift per benchmark, not the model outputs or scores.

## Payout

Two places are paid a fixed share of emissions, split 95% to 1st and 5% to 2nd, like the other tournaments. For now the side tournament is funded from the 30% burn share. The final value is decided later.

| Result | 1st | 2nd |
| --- | --- | --- |
| First edition | Round 3 winner | Round 3 runner-up |
| The winner beats the boss | Round 3 winner | Round 3 runner-up |
| The boss holds | The champion who owns the boss | Round 3 winner (proposed, not final) |

The validator records these payouts. Weight setting does not read them yet (planned), so nothing is paid on chain until it does.

## Code review

Before round 1, every entry goes through the same challenger code review as the main tournaments. For this tournament the reviewer allows one thing a normal script may not do: read the validator-placed answers file at `ANSWERS_PATH`. It allows nothing else, such as other files, the network, or hidden data in the repository.

- A clean review passes.
- A flagged review, or one that needs a human, holds that miner. The tournament and other miners go on. An operator reads the flag and either agrees (you are out) or skips it (you play).
- A review that crashes holds that miner, too.

Review is an LLM check and is a floor, not the full rule. See [Policy](miner.md#policy).

## Check list before you commit

- Answers file passes `check_answers`.
- Every completion is about its own question. No pool-like text, no encoded blobs.
- `MINER_ANSWERS_SHA256` and `MINER_ANSWERS_URL` set, and the miner restarted.
- The URL stays up until the reveal is done.
- The repository reads answers only through `ANSWERS_PATH` and does nothing that needs internet.
- Your script saves full weights.
- Commit early, not in the last minutes.

## Open rules

| Open | Decision | Current default |
| --- | --- | --- |
| D1 | Where the 5,000 pool questions come from | Train data plus the eligible test pool, and drawn ids are removed from the train file |
| D2 | Who may write the answers | Any model, including APIs. No declaration, since it cannot be checked |
| D3 | Advancement | Cut 8, 4, 1 (WanderingWeights, 26 Dec); 500 more questions while a cut is not separable at paired 99% |
| D4 | The boss | Decided (WanderingWeights, 26 Dec): the previous champion; in the first edition a baseline only |
| D5 | Scan embedder and threshold | Open embedder, at most 1% false drops. Threshold TBD |
| D6 | Benchmarks, sizes, allowances | Gate rule decided (26 Dec). Allowances as in the table above; three are placeholders |
| D7 | Payout | Decided (26 Dec): 95/5 to 1st and 2nd from the burn share for now. 2nd when the boss holds is our default. Value TBD |
| D8 | File caps | 500 MB file cap only, so the validator can load the file; any number of rows per train id (WanderingWeights, 26 Dec) |
| D9 | Sampling | 4 completions per question, current decoding |
| D10 | Weights | Full weights every round |
| D11 | Dates and windows | 72 h to commit, 12 h reveal grace, 6 h clean and scan grace. Start date TBD |
