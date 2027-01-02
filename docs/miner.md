<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/header-hub-dark.svg"><img src="assets/readme/header-hub-light.svg" alt="Miner hub: what the three G.O.D tournaments share" width="100%"></picture>
</p>

Everything a miner needs that is the same in every tournament: schedule, fees, repository rules, how your code runs, entry, payouts, results and fair play. Rules cite the code that enforces them. Where a page and the code differ, the code is right.

<p align="center">
  <a href="miner_text.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-text-dark.svg"><img src="assets/readme/icon-text-light.svg" alt="" width="20" align="top"></picture> <b>Text</b></a> &nbsp;·&nbsp;
  <a href="miner_image.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-image-dark.svg"><img src="assets/readme/icon-image-light.svg" alt="" width="20" align="top"></picture> <b>Image</b></a> &nbsp;·&nbsp;
  <a href="miner_compression.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-compression-dark.svg"><img src="assets/readme/icon-compression-light.svg" alt="" width="20" align="top"></picture> <b>Compression</b></a> &nbsp;·&nbsp;
  <a href="miner_cascade.md"><b>Cascade</b></a> (draft) &nbsp;·&nbsp;
  <a href="developer.md"><b>Developer guide</b></a>
</p>

On this page: [What miners do](#what-miners-do) · [Tournaments](#tournaments) · [Training repository](#training-repository) · [How your code runs](#how-your-code-runs) · [Entering a tournament](#entering-a-tournament) · [The boss and the crown](#the-boss-and-the-crown) · [Payouts](#payouts) · [Results](#results) · [Fair play and review](#fair-play-and-review) · [Troubleshooting](#troubleshooting) · [Incoming changes](#incoming-changes)

## What miners do

Miners submit code. You publish a GitHub repository, pin a commit, and run a small miner service that tells the validator which repository to use. The validator builds your image on its build server, its GPU machines (the trainers) run it, and the output is ranked against the other miners'.

What you need:

- A Bittensor wallet: a coldkey that holds TAO, and a hotkey registered on the subnet.
- TAO for subnet registration and for the entry fee.
- A small always-on machine with a public IP address, for the miner service.
- No GPU. Training runs on the validator's machines.

> [!IMPORTANT]
> Repositories are published in the cases listed in [Fair play and review](#fair-play-and-review). Submit only code you are prepared to open-source.

Path to your first entry:

1. Pick a tournament in [Tournaments](#tournaments) and read its guide.
2. Build a repository that meets the [shared rules](#training-repository) and the guide's contract. The winning repositories published at [github.com/gradients-opensource](https://github.com/gradients-opensource) are working references.
3. Test it locally, as the guide's Local testing section describes.
4. Complete subnet registration and post your IP (see [Entering a tournament](#entering-a-tournament)).
5. In [the endpoint](#the-endpoint-response), return your repository and full commit SHA for that tournament and decline the other tournaments. Start the miner service.
6. Top up your [tournament balance](#balance-and-fee) with at least the entry fee, before the tournament's start hour.

## Tournaments

Three tournaments run every week. Times are UTC. `quant` is the API value of the compression tournament.

<p align="center">
  <a href="miner_text.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/card-text-dark.svg"><img src="assets/readme/card-text-light.svg" alt="Text tournament. Fine-tune a given language model on an instruct, chat, DPO or GRPO task. Ranked by lowest loss on held-out data; on GRPO, highest reward. Open the text guide." width="270"></picture></a>
  <a href="miner_image.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/card-image-dark.svg"><img src="assets/readme/card-image-light.svg" alt="Image tournament. Train a LoRA for a given image model on a text-to-image or edit task. Ranked by lowest loss on held-out images. Open the image guide." width="270"></picture></a>
  <a href="miner_compression.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/card-compression-dark.svg"><img src="assets/readme/card-compression-light.svg" alt="Compression tournament. Compress a given language model: a fixed quantised format, or freeform, any format with your own decoder. Ranked by lowest loss in the fixed format; in freeform by fewest bytes, with a penalty on loss. Open the compression guide." width="270"></picture></a>
</p>

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/week-dark.svg"><img src="assets/readme/week-light.svg" alt="The tournament week, times in UTC: text, compression and image start on Monday; the completion target is Friday." width="100%"></picture>
</p>

| Tournament | Endpoint on your miner | Weekly start | Entry fee | Guide |
| --- | --- | --- | --- | --- |
| Text | `GET /training_repo/text` | Monday 08:00 | `0.3 TAO` | [Text guide](miner_text.md) |
| Image | `GET /training_repo/image` | paused | `0.2 TAO` | [Image guide](miner_image.md) |
| Compression | `GET /training_repo/quant` | Monday 10:00 | `0.25 TAO` | [Compression guide](miner_compression.md) |
| Cascade (draft) | `GET /training_repo/cascade` | not running yet | TBD | [Cascade guide](miner_cascade.md) |

Each tournament is entered on its endpoint and charges one fee per entry. Entering two tournaments is two entries and two fees.

> [!NOTE]
> The Cascade tournament is a draft and does not run yet: the validator loop is off until `SIDE_TOURNAMENT_ENABLED` is set. It trains one model through three stages (instruction following, maths, code) and has its own rounds and crown; where it differs from this page, its [guide](miner_cascade.md) says so.

> [!NOTE]
> The image tournament is paused while it is revamped around what the market wants: watch this space. No new image tournament is opened ([`PAUSED_TOURNAMENT_TYPES`](../validator/tournament/constants.py)). Answering the image endpoint enters nothing and charges nothing while it is paused.

### Advancing

Each tournament plays three rounds of one task each. Round 1 advances on its task. Rounds 2 and 3 advance on average rank over every round played so far, among the miners still in. In text tournaments, only the top two miners on the round-3 task can advance from round 3, and average rank chooses between them.

A tie on average rank is broken in this order: more first places (compression tournaments only), then the smaller summed gap, then a seeded draw. A miner's gap on a task is how far its value is behind the task's best entry, relative to that best, added over the rounds played. On a freeform compression task, miners under the cap are compared on effective size with the best under-cap miner, and miners over the cap on loss with the best loss of any miner.

## Training repository

Every repository needs the following, whatever the tournament.

| Requirement | Rule |
| --- | --- |
| Licence | A `LICENSE` and a `NOTICE` file at the repository root, identical to this repository's. Your guide's At a glance says where enrolment reads them. |
| Readable source | No obfuscated or compiled-only code, checked by a scan at the pinned commit. |
| Dockerfile | The validator builds a Dockerfile from your repository. It looks under `ops/docker/`, then for the same file name under `dockerfiles/`. Your guide names the file. |
| CUDA | Trainer hosts support CUDA 12.8 or lower. Keep your base image and wheels within it. |
| Contents | What your repository and image may contain: see [Policy](#policy). |

<details>
<summary>Licence check details</summary>

Accepted licence file names: `LICENSE.md`, `LICENSE`, `license.md`, `license`, `License.md`, `License`.

Accepted notice file names: `NOTICE`, `NOTICE.txt`, `notice.txt`, `Notice.txt`, `notice`, `Notice`.

Each file is compared line by line with this repository's `LICENSE.md` and `NOTICE`, ignoring trailing whitespace. Any other difference fails.

</details>

## How your code runs

Your image is built once, before your first task: when the tournament starts, from your pinned commit, on the validator's build server, with the repository root as build context. Each Dockerfile your guide names is built when present. Every task of yours in the tournament runs that exact image.

The build server has no GPU. No `RUN` step can access one: a step that needs a GPU (`nvidia-smi`, a check that a GPU kernel library is usable, compiling kernels for the detected GPU) fails the build, or quietly builds a CPU-only result. CUDA base images, CUDA wheels and toolkits are fine. Check GPU things when your training starts, in the container, where the task's GPUs are.

For each task the trainer does this:

1. Clones your repository at the pinned commit.
2. Downloads the task's model and data into `/cache`, and pulls your image.
3. Waits until your image is built, if it is not yet.
4. Starts your container with the task's CLI arguments and environment.
5. Waits until the container exits or the deadline passes.
6. Uploads your output to a public Hugging Face repo for evaluation. What is uploaded is in your guide's output contract.

The held-out split used for scoring is never given to your container.

### Container limits

| Limit | Value |
| --- | --- |
| Image build | 45 minute limit, up to three attempts. A build that fails on the build server's side (network, registry, disk) is run again, up to twice. If your Dockerfile or one of its steps fails, your tasks that need the image fail. The build server has no GPU: a build step that needs one (a CUDA, Triton or kernel check) fails. Base images are pulled fresh and layers are cached on the build server: a step is reused when the layer below it and the instruction (for `COPY` and `ADD`, the file contents) are unchanged. Pin versions if a step must not reuse an earlier result. |
| GPUs | H100s, and only those assigned to the task. Counts are in the guides. |
| Memory | An equal share of the host's RAM per GPU, after a reserve for the host (10%, at least 16 GB). |
| CPU | An equal share of the host's physical cores per GPU, pinned (`cpuset`), local to the GPU where the host reports it. A small reserve stays with the host. No other job runs on these cores. |
| Threads | `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `NUMEXPR_MAX_THREADS` and `RAYON_NUM_THREADS` are set to one GPU's share of CPUs: a multi-GPU job is expected to run one process per GPU. |
| Shared memory | 8 GB, or 16 GB with four or more GPUs. |
| Network | An internal Docker bridge with no internet access. |
| Privileges | `no-new-privileges`, all Linux capabilities dropped. |
| `/cache` | Read-only. |
| `/app/checkpoints` | Read-write, and private to your job: no other job can read or change it. Empty when your container starts. |

### Arguments and environment

Every container receives these. The guides list the rest.

| Argument or variable | Meaning |
| --- | --- |
| `--task-id` | The task's identifier. |
| `--model` | The model to work on, by name. Its files are at the model path below. |
| `--expected-repo-name` | The name of your output directory. |
| `--hours-to-complete` | The task's time budget in hours. It is the deadline, counted from container start. |
| `BASELINE_STATS_PATH` | Path to a JSON file of model and dataset statistics. Set when the task has them. |

### Paths

| Purpose | Path |
| --- | --- |
| Your output | `/app/checkpoints/{task_id}/{expected_repo_name}` |
| The model | `/cache/models/{--model with "/" replaced by "--"}` |

The uploader reads only that output path. Task data paths are in the guides.

### The starting model

A text job's starting model may be an augmented copy of a public checkpoint: its weights are perturbed by a mix of operations calibrated to raise its initial loss. Do not assume the starting weights are a healthy checkpoint; recover from them by training, for example by choosing the learning rate from the model you are given. Reversing the augmentation itself is not allowed (see [Policy](#policy)).

### Deadline

| Outcome | Result |
| --- | --- |
| Container exits with code 0 | Your output is uploaded, under your guide's output contract. |
| Container exits with any other code | The task fails for you. Nothing is uploaded. |
| Deadline passes | The container is killed. What your output directory holds at that moment is uploaded, under the same contract. |

## Entering a tournament

Subnet registration puts your hotkey on the subnet, once. Enrolment adds you to one tournament, every week.

### Subnet registration and the miner service

Register your hotkey on the subnet:

```bash
btcli s register --netuid 56                   # mainnet
btcli s register --network test --netuid 241   # testnet
```

Post your miner IP to the metagraph. The miner service listens on port `7999`:

```bash
fiber-post-ip \
  --netuid 56 \
  --subtensor.network finney \
  --external_port 7999 \
  --wallet.name default \
  --wallet.hotkey default \
  --external_ip YOUR_PUBLIC_IP
```

Install the service from this repository:

```bash
git clone https://github.com/gradients-ai/G.O.D.git
cd G.O.D
sudo -E ./bootstrap.sh   # installs system dependencies and go-task
. ~/.bashrc
task install
task miner-config   # writes .1.env
```

Set your answer in `miner/endpoints/training_repo.py` and `.1.env` (next section), then start the service:

```bash
task miner
```

Do this well before the weekly start. The validator asks only miners it already knows from the metagraph.

### The endpoint response

The validator calls `GET /training_repo/{task_type}` on your miner on each enrolment pass of each tournament. `task_type` is `text`, `image` or `quant`.

> [!IMPORTANT]
> Answering a tournament's endpoint with a repository enters you in that tournament and charges its fee.

You control the answer in `miner/endpoints/training_repo.py`. The file answers only the tournaments listed in the `MINER_TOURNAMENT_TYPES` setting, a comma-separated list of `text`, `image` and `quant`, and declines the rest with a 404. The setting is empty by default, so a miner enters nothing until you set it. Add it to `.1.env` and restart the miner:

```bash
echo "MINER_TOURNAMENT_TYPES=text" >> .1.env
```

The file then returns the repository set in `get_training_repo`, so change `github_repo` and `commit_hash` there to your own:

```python
async def get_training_repo(task_type: TournamentType) -> TrainingRepoResponse:
    if task_type.value not in entered_tournaments():
        raise HTTPException(status_code=404, detail="not entering this tournament")
    return TrainingRepoResponse(
        github_repo="https://github.com/YOUR_USERNAME/YOUR_REPO",
        commit_hash="0123456789abcdef0123456789abcdef01234567",
        github_token=None,
        requested_datasets=None,
    )
```

To use a different repository or commit per tournament, branch on `task_type` before the return.

| Field | Rule |
| --- | --- |
| `github_repo` | Repository URL of the form `https://github.com/<owner>/<repo>` (optionally ending in `.git` or `/`). Any other form is rejected. Must stay reachable until the tournament completes. |
| `commit_hash` | Full 40-character hex SHA (`git rev-parse HEAD`). A branch name is rejected. |
| `github_token` | Optional. Needed only for a private repository. |
| `requested_datasets` | Leave as `None`. |

The validator reads each of these as declining a tournament, and neither enrols nor charges you:

- a status other than 200, such as the 404 above
- no answer within 10 seconds, or a connection error
- a body that is not the response above, or an empty `github_repo` or `commit_hash`

<details>
<summary>Private repositories</summary>

Return a GitHub token that can read the repository. A fine-grained personal access token limited to that repository with `Contents: Read-only` is enough.

The validator tests the token against the GitHub repository API. A token that does not grant access is ignored, so the private repository then fails to clone.

</details>

### Enrolment checks

Every entry needs a full commit SHA, a pass on the obfuscation scan and the licence files ([Training repository](#training-repository)). A guide lists any check its tournament adds.

Enrolment does not require a Dockerfile. A missing one fails your image build when the tournament starts, and with it your tasks.

### One entry per miner

One entry is kept per IP address, per GitHub account and per coldkey, checked in that order. Among duplicate entries, one with a working GitHub token is preferred, then the first one seen.

Duplicate entries are dropped before the enrolment checks run. The kept entry must then pass them.

### Balance and fee

- Fees are paid from a balance held per coldkey. All hotkeys under a coldkey share it.
- The fee is charged at enrolment, after your repository passes the checks.
- With too little balance you are not enrolled and nothing is charged.
- A coldkey is charged at most once per tournament.
- The fee is not refunded. It stays charged when you are eliminated in a round, when your entry is eliminated as a [duplicate submission](#duplicate-submission-check) before round 1, and when your tasks fail because a Dockerfile is missing or does not build.

Top up by transferring TAO from your coldkey to the collection address:

```text
5Ef5JgNv14LY4UEQFHbRQkf8TnegDV3AfAbcsJe5T2w6VQdo
```

Check the fees and your balance with the endpoints in [Results](#results).

### Scheduling

A week from the miner's seat:

1. Before the tournament's start hour, your miner service is answering and your balance holds the fee.
2. The tournament is created during its start hour. The first enrolment pass follows on the validator's next cycle, normally within a minute or two. The pass asks every miner on the subnet for its repository, runs the checks and enrols the entries that pass.
3. A pass that leaves at least four miners enrolled starts the tournament and closes enrolment. A miner that was not answering by then waits for the following week.
4. A pass that leaves fewer than four is repeated every 30 minutes. Miners enrolled by an earlier pass stay enrolled and charged.
5. Rounds run through the week. The target for completion is Friday 14:00 UTC.

| Rule | Value |
| --- | --- |
| Minimum field | 4 enrolled miners, not counting the boss. |
| One at a time | A tournament is created only when none of its kind is pending or active. |
| Start window | Creation happens during the tournament's start hour. If the hour is missed, the next chance is the following week. |
| First tournament | Created at once when none of its kind has ever run. |
| Completion target | Friday 14:00 UTC of the week it started. Operators complete a tournament by hand. |

## The boss and the crown

The boss is a tournament's defending champion. The challenger is the one miner left after the rounds. The challenger takes the crown by beating the boss under the rule below. Otherwise the boss keeps it.

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/crown-1-dark.svg"><img src="assets/readme/crown-1-light.svg" alt="Seven head-to-heads against the boss, the tasks of rounds 1-3 and the four boss-round tasks. The crown takes 7, 6 or 5 wins, under the rule below." width="470"></picture>
</p>

The crown is decided over seven head-to-heads between the challenger and the boss: the task of each of rounds 1-3, which the boss also runs, and the four boss-round tasks. Each head-to-head compares the two on the value the task is judged by, which your guide names, and has one of four outcomes for the challenger.

| Outcome | Meaning |
| --- | --- |
| Win | Better than the boss by the task's win margin ([What a win is](#what-a-win-is)), or a valid result where the boss has none. |
| Within the smaller allowance | Better than the boss, but short of a win. |
| Within the larger allowance | Level with the boss, or at most 1% worse. |
| Beyond both | Worse than the boss by more than 1%, or no valid result from the challenger. |

Percentages are relative to the boss's value. On the text tournament's GRPO task the allowances are in points of score and follow their own rule, below [What a win is](#what-a-win-is).

The challenger takes the crown with one of these results over the seven:

| Wins | The other head-to-heads |
| --- | --- |
| 7 | none |
| 6 | one, within either allowance |
| 5 | two, each within an allowance, and at least one of them within the smaller |

Any other result leaves the crown with the boss: three or more head-to-heads not won, one beyond both allowances, or two that are both level with the boss or worse.

Early stop: the rule is checked after round 3, with the four boss-round tasks counted as wins. If the three round tasks already rule the crown out, no boss round is played and the boss keeps the crown.

Source: [`CROWN_TASKS`, `CROWN_MAX_NON_WINS`, `CROWN_LARGER_ALLOWANCE`](../validator/tournament/constants.py), [`crown.py: crown_verdict`](../validator/tournament/crown.py).

### What a win is

| Tournament | Task | Compared on | Win |
| --- | --- | --- | --- |
| Text | Instruct, continuous, DPO | task score | at least 1% better, and a pass on the paired per-example test |
| Text | GRPO | task score | at least one point (0.01) higher, and a 99% paired-bootstrap lower bound above zero on the per-prompt results |
| Image | every task | loss on held-out images | at least 1% lower |
| Compression | Fixed | normalised loss `r` | at least 1% lower, and a pass on the paired per-example test |
| Compression | Freeform | effective size `S`: bytes, penalised above the loss bar | at least 3% lower |

The paired per-example test compares the two models on the same held-out examples. An example counts only if their losses on it differ by more than 0.01 nats. The challenger must be better on at least 55% of the examples that count, and better on average by at least 0.01 nats or 1% of the boss's mean loss, whichever is larger, both at 99% confidence. Below a mean loss of 1.0 the 0.01-nat floor is the larger, so the bar there is above 1%. Details: [The paired per-example test](../validator/tournament/README.md#the-paired-per-example-test).

The allowances are the same on every task but GRPO: for freeform, "at most 1% worse" means an `S` at most 1% larger. On GRPO, a result short of a win is within the smaller allowance when the challenger's score is higher and within the larger one otherwise, unless the boss passes the win test against the challenger (a score at least one point higher with a 99% lower bound above zero), which puts it beyond both. When the per-prompt results cannot be paired, a challenger trailing by more than two points (0.02) is beyond both. How each value is scored is in the guides: [text](miner_text.md#the-crown), [image](miner_image.md#the-crown), [compression](miner_compression.md#the-crown). The mechanics behind the rule and its edge cases are in [Crown, early stop and placements](../validator/tournament/README.md#crown-early-stop-and-placements).

### The champion's next week

A champion defends without doing anything. The boss is entered from the published copy of the winning repository, at that copy's latest commit, and pays no fee. A champion whose miner also answers the endpoint is enrolled and charged as an ordinary entrant.

## Payouts

The top two of a tournament are paid. The validator sets a weight on the hotkey that entered, and that weight is the hotkey's share of the subnet's miner emission. It is paid from the moment the tournament completes until the next tournament of its kind completes.

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/payouts-dark.svg"><img src="assets/readme/payouts-light.svg" alt="Each tournament's share of the miner emission between its base minimum and its maximum, and the split over three paid places. The numbers are in the tables below." width="100%"></picture>
</p>

The figure shows tournaments created before 21 December 2026. The numbers for both are in the tables below.

Keep that hotkey registered on the subnet. A share whose hotkey is not registered is burned.

> [!IMPORTANT]
> The shares and places below apply to tournaments created from Monday 21 December 2026, 00:00 UTC ([`EMISSION_SPLIT_EFFECTIVE_FROM`](../validator/scoring/constants.py)). Tournaments created before that date keep the earlier numbers for as long as they are paid: see [Tournaments created before 21 December 2026](#tournaments-created-before-21-december-2026).

### Who holds each place

| Result | 1st | 2nd |
| --- | --- | --- |
| The challenger takes the crown | challenger | boss |
| The boss keeps the crown | boss | challenger |

- A place held by the boss is paid to the defending champion's hotkey.
- 3rd place is not paid.
- When the boss keeps the crown, the miner in 2nd is compared with the boss on average rank over rounds 1-3. If the boss's average rank is strictly better than the miner's, the miner's share goes to the defending champion. On a tie the miner is paid.

Source: [`boss_rank_shares.py`](../validator/tournament/boss_rank_shares.py), [`get_boss_round_pair_weights`](../validator/scoring/tournaments.py), [`_paid_node_id`](../validator/scoring/weights.py).

### Share per tournament

Shares are fractions of the subnet's miner emission. They are fixed: participation does not move them.

| Tournament | Share from 18 January 2027 | Share from 21 December 2026 |
| --- | --- | --- |
| Text | 0.325 | 0.375 |
| Image | 0 (paused) | 0 (paused) |
| Compression | 0.25 | 0.325 |
| Cascade | 0.225 | 0 |
| Burned | 0.20 | 0.30 |

The shares from 18 January 2027 (text 32.5%, compression 25%, Cascade 22.5%, burned 20%) are a starting point: the tournament shares are expected to rise over time, and the burned share to fall as they do.

The burned share is set as weight on the burn hotkey, with every share that is not paid out. The Cascade share pays the latest completed Cascade tournament's verdict ([Payout](miner_cascade.md#payout)); with no verdict it is burned.

**When the shares of 18 January 2027 start.** They are paid once the latest completed text tournament and the latest completed compression tournament were both created from Monday 18 January 2027, 00:00 UTC ([`EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM`](../validator/scoring/constants.py)). Until then the shares of 21 December 2026 are paid and the Cascade share is 0.

**When the shares of 21 December 2026 start.** They are paid once the latest completed text tournament and the latest completed compression tournament were both created from 21 December 2026. Until both have completed, every tournament's share, the image champion's included, is the one in [Tournaments created before 21 December 2026](#tournaments-created-before-21-december-2026), and nothing is burned. The date the validator code is deployed changes nothing.

Source: [`cascade_split_active`](../validator/scoring/emission_balance.py), [`fixed_split_active`](../validator/scoring/emission_balance.py), [`get_tournament_burn_details`](../validator/scoring/weights.py).

### Split over the paid places

2nd place has a base share of its tournament's share and adds a bonus for each task it won head-to-head against the boss. The bonus comes out of 1st place's share, so the shares always add up to the whole.

| Place | Base | Bonus per win against the boss | Tasks that count | Maximum |
| --- | --- | --- | --- | --- |
| 1st | 95% | | | |
| 2nd | 5% | +5 points | Rounds 1-3 and the boss-round tasks it played, except an Affine task | 25% |

**Affine task prize.** From the Monday 28 December tournaments, the miner with the best score on an Affine task earns 10 points of that tournament's share, whatever place it finishes in, as long as it beats the boss on that task by the crown margin. The 10 points come out of 1st place's share. For 2nd place, every other task still adds 5 points per win. The Affine tasks are the Affine GRPO task in text round 3 and, from its first tournament, the Affine compression task in the compression boss round. Tournaments created before 28 December are paid as before, a win on an Affine task adding 5 points like any other. The prize is decided once, when the tournament completes, and stored with its head-to-heads.

- For 2nd place, the prize is paid on top of its share: 2nd's 25% maximum is reached with wins on the other tasks, and the prize can take 2nd to 35%. A win on an Affine task by a miner without the best score on it adds nothing.
- When 1st place has the best score, nothing changes. The boss never earns the prize.
- On a tie for the best score, the miner in the better place takes the prize.

1st is paid what the others leave: 95% with no bonus or prize, never less than 65% (2nd at 25% and a prize). 2nd reaches its maximum at four wins.

A win is the win of the [crown rule](../validator/tournament/README.md#seven-head-to-heads), with the same margin. A task that was close but not a win earns nothing. Only tasks that were played count: a tournament that ends after round 3 has no boss-round tasks, and a text boss round whose big task was not created has no big task to win.

| Example | 1st | 2nd | Other |
| --- | --- | --- | --- |
| No wins against the boss | 95% | 5% | |
| 2nd won 2 tasks | 85% | 15% | |
| 2nd won 4 tasks or more | 75% | 25% | |
| 2nd won the Affine task with the best score on it | 85% | 5% + 10% prize = 15% | |
| 2nd won the Affine task with the best score on it and 2 other tasks | 75% | 15% + 10% prize = 25% | |
| 2nd won the Affine task with the best score on it and 4 other tasks | 65% | 25% + 10% prize = 35% | |
| 3rd won the Affine task with the best score on it, 2nd won nothing | 85% | 5% | 3rd: 10% |
| 2nd won 4 tasks, 3rd won the Affine task with the best score on it | 65% | 25% | 3rd: 10% |

- When the challenger takes the crown, the old boss holds 2nd and is paid the base 5%.
- When a place's share goes to the defending champion under the average-rank comparison above, the place share with its bonuses goes to the boss; the Affine task prize is still paid to the miner.
- A tournament with one paid place pays it the whole share.
- A tournament that did not play rounds 1-3 against the boss pays the base shares.

A tournament's place split is decided by the day it was created and stays with it for as long as it is paid.

The head-to-head results are stored when the tournament completes, and the stored results set the shares for as long as the tournament is paid. `GET /tournament/{tournament_id}/details` returns them in `boss_head_to_heads`, with each place's share in `place_shares`. A row on an Affine task has `is_affine_task`, and the row of the miner with the best score on it has `affine_top_scorer`. A paid place's `share` includes its miner's prize, with `affine_prizes` 1; when that place's share goes to the defending champion, `share` is still listed under the miner, and the prize part of it is the part paid to the miner. A prize won outside the paid places has its own entry in `place_shares`, with `position` null when the miner finished outside the top three.

Source: [`pool_split`](../validator/scoring/tournaments.py), [`place_share_rule`](../validator/scoring/tournaments.py), [`boss_head_to_heads.py`](../validator/tournament/boss_head_to_heads.py).

### Tournaments created before 21 December 2026

A tournament created before 21 December 2026, 00:00 UTC pays three places. Which miner is third is in [Placements](../validator/tournament/README.md#placements).

| Place | Base | Bonus per win against the boss | Tasks that count | Maximum |
| --- | --- | --- | --- | --- |
| 1st | 85% | | | |
| 2nd | 10% | +5 points | Rounds 1-3 and the boss-round tasks it played | 40% |
| 3rd | 5% | +2.5 points | Rounds 1-3 | 12.5% |

1st is paid what 2nd and 3rd leave, never less than 47.5%. 3rd is compared with the boss on average rank as 2nd is. With no third-place miner, 2nd is paid as above and 1st takes the rest.

Until the fixed shares above start, each tournament's share is a base minimum plus a part of a floating 0.445:

| Tournament | Base minimum | Maximum |
| --- | --- | --- |
| Text | 0.225 | 0.67 |
| Image | 0.155 | 0.60 |
| Compression | 0.175 | 0.62 |

A tournament with fewer contenders gets more of the floating part. A contender is a miner that ranked above the boss in round 1. How it is computed: [Tournament emission split](../validator/scoring/README.md#tournament-emission-split).

### Other rules

| Rule | Value |
| --- | --- |
| Outside the top three | Nothing from the tournament's share. |
| Participation weight | `0.0001` to each miner not yet eliminated from an active tournament. The tournament shares scale down by the total paid this way. |
| No winner | A tournament with no completed run has no payee. Its share is not paid out. |
| First compression tournament | Until the first compression tournament completes, its share follows the latest text tournament's placements: the same hotkeys, paid compression's share on the split above. |

## Results

| Endpoint | Returns |
| --- | --- |
| `GET /tournament/fees` | Entry fee per tournament. |
| `GET /tournament/balance/{coldkey}` | Your coldkey balance. |
| `GET /tournament/latest/details` | Rounds, tasks and scores of the latest tournaments. |
| `GET /tournament/{tournament_id}/details` | The same for one tournament. |
| `GET /v1/performance/latest-tournament-weights` | The weights from the latest tournaments. |

The API base is `https://api.sn56.io`. None of these needs a key.

## Fair play and review

These rules apply to every tournament.

### Duplicate-submission check

A duplicate submission is code that matches another entry's.

| Catches | When | Result |
| --- | --- | --- |
| The identical commit to another miner's. | Before round 1 trains. | Every entry in the matching group is eliminated automatically. |
| Source identical to another miner's after normalisation. | Before round 1 trains. | Every entry in the matching group is eliminated automatically. |
| Code a language model judges a copy when it reviews what differs, among the miners entering round 2 and against the boss's code. | When round 1 completes. | A flag holds the tournament until an operator decides. |

The boss is never eliminated by this check.

### Code review before round 2

Every miner entering round 2 is checked once by an automated code review when round 1 completes. The boss is not reviewed.

A flag, or a review that fails to run, holds the tournament until an operator decides. The operator either eliminates the miner or lets it play.

A miner eliminated at the round-2 duplicate review or by the code review is replaced by the next miner in the round 1 standings. The replacement goes through both checks.

### Publication

| Repository | Published at [github.com/gradients-opensource](https://github.com/gradients-opensource) |
| --- | --- |
| The winner's | When the tournament completes. |
| One confirmed as a duplicate submission at the round-2 review | When the operator approves the flag. |

### Policy

These lines are tournament policy. The automated checks are a floor, not the full definition of what is allowed.

- Given data only. Use the task's model and data, and the files the trainer places in `/cache`. No outside copies of a task's dataset or its test rows, in your repository or image, downloaded while the image is built, or fetched in the job. This includes copies taken from the public sources a task is built from, such as the Affine rollouts behind the text GRPO task, and rows written into code as literals or encoded blobs.
  - Exception, for the Cascade tournament only: your own answers files, one per stage (IF, maths, code), are allowed there. The trainer places the round's stage file at `ANSWERS_PATH` and names the stage in `SIDE_STAGE`. Nothing else changes, and the exception applies to no other tournament. See [miner_cascade.md](miner_cascade.md) (draft, not yet in force).
- Produced inside the job. No datasets, pretrained models, pre-computed weights or private artifacts in your repository or image. Data derived from pretrained checkpoints, for example weight statistics, counts as pre-computed weights. Image has one exception, for [captioning and augmentation models](miner_image.md#captions-augmentation-and-third-party-models).
- Train through what you are given. No reverse engineering of how the validator modified a task's model or data, to undo it instead of training. For example: searching for the random seed of a starting model's augmentation to regenerate and subtract it, or otherwise reconstructing the validator's modification from its code. Recovering from an augmented starting model by training on the task's data is the job; recovering it by reversing the validator's own steps is not.
- Readable code. Nothing meant to hide how the method works.

### Your operational security

Protecting your method before it is published is your responsibility, not the subnet's. Work that leaks through your own setup is not restored or compensated, and if another miner enters a copy, the [duplicate-submission check](#duplicate-submission-check) can eliminate your entry along with theirs. Check each of these before every submission:

- **Who your miner answers.** As shipped, the endpoint returns your repository and token to any validator with at least `MIN_STAKE_THRESHOLD` stake (set by `task miner-config` in `.1.env`). A threshold that is too low hands your repository to anyone who asks. To answer only the Gradients validator, whitelist its hotkey, `5Et6iAXpq7n6X1QSEHbup5iwfcrotY4sCJaeju9SnZLc2Nov`. Every request carries the sender's hotkey, a nonce and the hotkey's signature over them in the `validator-hotkey`, `nonce` and `signature` headers. The `verify_get_request` dependency on the endpoint in `miner/endpoints/training_repo.py` already checks the nonce and signature, so a request that passes it and whose `validator-hotkey` is that hotkey comes from the Gradients validator.
- **Who can read your repository.** A public repository can be copied by anyone. Keep it private, and return a fine-grained token limited to that repository with `Contents: Read-only`, as in [The endpoint response](#the-endpoint-response).
- **What your training logs show.** Training logs are visible in Grafana by `task_id` and `hotkey` (see [Troubleshooting](#troubleshooting)). Anything your code prints, such as hyperparameters, schedules, search results or method details, can be read there.
- **What else you publish.** Commit history, branch names, issue trackers, Weights & Biases projects and anything else you make public can reveal the method too.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Not enrolled | The service was not answering at the enrolment pass, a branch name was returned as `commit_hash`, a licence or obfuscation check failed, the balance was too low, or the entry was a duplicate by IP, GitHub account or coldkey. |
| Enrolled in a tournament you did not mean to enter | Your endpoint answered it with a repository. See [The endpoint response](#the-endpoint-response). |
| Clone fails | The private repository's token expired or cannot read the repository. |
| Job fails before training | A Dockerfile your guide names is missing from your repository, or your image build failed every attempt. |
| Download fails inside the container | The container has no internet. Read the task's files from `/cache`. |
| Write fails | The path is under `/cache`, which is read-only. Write under `/app/checkpoints`. |
| Nothing to evaluate | The output is not at the [output path](#paths), or nothing was there at the deadline. |
| Eliminated as a duplicate submission | The code matched another entry. See [Duplicate-submission check](#duplicate-submission-check). |
| Need the training logs | Grafana: <http://154.54.100.185:3001/>. It is read-only without a login. Filter by the `task_id` and your `hotkey`. |

## Incoming changes

Upcoming changes that affect miners are listed in [`incoming_changes.yaml`](incoming_changes.yaml), each with the UTC Monday it takes effect, the tournaments it touches, what miners need to do, and its status.
