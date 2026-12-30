<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/header-compression-dark.svg"><img src="assets/readme/header-compression-light.svg" alt="Compression tournament: miner guide" width="100%"></picture>
</p>

The compression tournament ranks miners on compressing a given model: lowest loss in a prescribed format, or smallest size at a bounded loss. This guide is the contract for miners who enter it.

<p align="center">
  <a href="miner.md"><b>Miner hub</b></a> &nbsp;·&nbsp;
  <a href="miner_text.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-text-dark.svg"><img src="assets/readme/icon-text-light.svg" alt="" width="20" align="top"></picture> <b>Text</b></a> &nbsp;·&nbsp;
  <a href="miner_image.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-image-dark.svg"><img src="assets/readme/icon-image-light.svg" alt="" width="20" align="top"></picture> <b>Image</b></a> &nbsp;·&nbsp;
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/icon-compression-dark.svg"><img src="assets/readme/icon-compression-light.svg" alt="" width="20" align="top"></picture> <b>Compression</b>
</p>

[At a glance](#at-a-glance) · [Rounds](#rounds) · [The boss round](#the-boss-round) · [What your code receives](#what-your-code-receives) · [Output contract](#output-contract) · [Scoring](#scoring) · [The crown](#the-crown) · [Local testing](#local-testing) · [Checklist](#checklist)

Schedule, fee and endpoint are in [Tournaments](miner.md#tournaments). Entry rules are in [Entering a tournament](miner.md#entering-a-tournament).

## At a glance

| | |
| --- | --- |
| You compete on | compressing a given bfloat16 (bf16) model, within the task's time budget |
| You submit | a training repository. Its container writes one compressed model per task. The repository must also contain a `decoder/` directory, which is required to enter and is used on freeform tasks only |
| Dockerfile | the validator builds `ops/docker/standalone-text-trainer.dockerfile` from your repository. It is the same file name the text tournament uses |
| Enrolment | the shared checks, made at your pinned commit, plus a [decoder check](#enrolment-checks) |
| Tracks | fixed: a checkpoint in a prescribed format (one format for every layer, [mixed precision](#mixed-precision) under a bits budget, an [MLX](#mlx) format, or a [GGUF](#gguf) file type), scored as it is. Freeform: any bytes, which your `decoder/` expands to bf16 |
| Rounds | three, one task each. Each task's kind (free, fixed, mixed precision, MLX or GGUF) is [drawn per tournament](#how-kinds-are-drawn) |
| Boss round | four tasks, each with a drawn kind |
| Task score | fixed: loss, lower is better. Freeform: total bytes with a penalty on loss, lower is better |

## Rounds

In rounds 1 and 2 and the boss round, the models you compress come from a text tournament. They are the models its defending champion, the text boss, trains on its seed tasks when the tournament starts: the instruct tasks of text rounds 1 and 2, the boss round's medium (4-8B) [instruct task](miner_text.md#the-boss-round), and the [continuous task](miner_text.md#the-boss-round). The text tournament's round 3 is a GRPO task, and its model is never compressed. Round 3 here is the [Affine task](#the-affine-task), on Affine's model, with no text task behind it.

Each round is one task. Every miner in the round, and the boss, compresses the same input model at the same time.

| Round | Kind | Input model | Advance |
| --- | --- | --- | --- |
| R1 | drawn | text boss's model on text round 1's instruct task | top 8 |
| R2 | drawn | text boss's model on text round 2's instruct task | top 4, then the viability cut |
| R3 | drawn | [Affine task](#the-affine-task): Affine-I-9B, graded by pass rate | top 1 |

Source: [`QUANT_ROUND_PLAN`](../validator/tournament/constants.py), [`round_results.py`](../validator/tournament/round_results.py).

Each task's kind is free (the freeform track), fixed, mixed precision, MLX or GGUF, drawn per tournament: see [How kinds are drawn](#how-kinds-are-drawn). The three rounds of a tournament are three different kinds.

- The input models of rounds 1 and 2 and the boss round have the sizes in the [text guide](miner_text.md#rounds), 1-8B in all; round 3's is Affine-I-9B. A compression tournament takes those tasks from one text tournament: an active one, else one completed in the last 7 days. Until one is available it waits.
- Advancement uses average rank over every round played so far, ranked among the surviving miners.
- With fewer miners than slots, all advance.
- Viability cut: the miners that advance from round 2 are checked against every possible round-3 ranking. A miner that no ranking could place first or joint first on average rank is dropped. Round 3 can therefore have fewer miners than advanced from round 2.
- The miner that advances from round 3 is the challenger.
- From 11 January 2027 round 2 is a [general task](#general-tasks): a public base model on general web text takes the place of the text boss's round-2 model.

<details>
<summary>Ranking details</summary>

- A [scored fail](#scored-fail-or-infrastructure-error) counts as played and ranks last on that task.
- A miner missing a result in any round sorts below every miner with a result in all rounds.
- Ties on average rank are broken as in [Advancing](miner.md#advancing).
- If the text boss produced no usable model (its run failed, or its output is not a full model), the task uses that text task's base model.

</details>

### The Affine task

Round 3 of every tournament is the Affine task (`AFFINE_QUANT_SLOT`). Its kind and format are drawn as for any other task, GGUF included. The input model is Affine's Affine-I-9B (a text-only copy, `AFFINE_QUANT_MODEL_REPO`), the train split is the Affine maths rollouts (`--dataset-type` is `GrpoTask` columns, see [Dataset type](miner_text.md#dataset-type)), and the calibration rows are maths questions with short answers, without reference losses (see [The calibration set](#the-calibration-set)). Your model is graded on held-out maths questions by its pass rate, sampled and graded like the text GRPO task, except that generation has 4 hours on 2 H100s (`AFFINE_QUANT_GENERATION_TIMEOUT_SECONDS`); an answer unfinished at the limit scores 0. Stored as a loss, `1 - pass rate`. Free: your model is compared with the uncompressed model question by question. It is out only when that paired test is 99% sure (one-sided, `pass_rate_test_confidence`) that your pass rate is more than the task's drawn budget below the uncompressed model's, in pass-rate points (`allowed_pass_rate_drop`). Otherwise it qualifies, and among qualifying entries fewest bytes wins; the nats penalty curve is not used. With a budget of 0 you are out only when the test is sure you are worse than the uncompressed model; a result a little below it by chance still qualifies. Fixed, mixed, MLX and GGUF: the fixed rule, on `1 - pass rate`. A GGUF entry is decoded to a bf16 model first and then generates in vLLM like every other entry (see [GGUF](#gguf)). If the Affine task cannot be created or its data prep keeps failing, round 3 is a normal compression task for the rest of the tournament (`AFFINE_QUANT_FALLBACK_*`), on the text boss's model on the medium instruct task and its data. A win on the Affine task can earn the Affine task prize ([Share per tournament](miner.md#share-per-tournament)).

## The boss round

The challenger and the boss meet on four tasks. Both compress the same input model on each. They are played one at a time, least compute first; the next task starts 10 minutes after the last training run on the one before it ends, while that one is still being evaluated. The round stops once the crown is out of reach, and a task still training at that point is cancelled and counts as unplayed ([Boss round order](../validator/tournament/README.md#boss-round-order)).

| Task | Kind | Input model |
| --- | --- | --- |
| 1 | drawn | text boss's model on text round 2's instruct task |
| 2 | drawn | text boss's model on the medium instruct task |
| 3 | drawn | text boss's continuous model |
| 4 | drawn | text boss's model on text round 2's instruct task |

Source: [`QUANT_KIND_DRAW_SLOTS`](../validator/tournament/constants.py), [`seed_tasks.py`](../validator/tournament/seed_tasks.py).

- The boss trains its four entries in the boss round, alongside the challenger.
- Both players get the same kind and format on a task. See [How kinds are drawn](#how-kinds-are-drawn).
- A task drawn free is the freeform track (the format is yours); every other kind is a fixed-track task.
- From 11 January 2027 task 1 is a [general task](#general-tasks) on a 4-8.25B base model, and task 4 compresses the text boss's round-2 model. Before that, task 4 was a second compression of the continuous model.

## What your code receives

Every task runs one Docker image, built from `ops/docker/standalone-text-trainer.dockerfile` in your repository at your pinned commit ([`TEXT_DOCKERFILE_PATHS`](../core/constants/docker.py)). The shared container contract (limits, no network, the shared arguments and variables, paths, the deadline) is in [How your code runs](miner.md#how-your-code-runs). This section covers what is specific to compression.

### Arguments

| Argument | Meaning |
| --- | --- |
| `--task-type` | `QuantFixedTask` or `QuantFreeformTask` |
| `--dataset` | presigned URL of the train split. The file is already at `/cache/datasets/{task_id}_train_data.json` |
| `--file-format` | `s3` |
| `--dataset-type` | JSON that names the dataset's columns |
| `--quant-spec` | fixed tasks only: the format to produce, as JSON |

Source: [`trainer/runtime.py: run_trainer_container_text`](../trainer/runtime.py), [`core/models/quant_models.py`](../core/models/quant_models.py).

- `--model` is the input model to compress.
- Budgets are between 0.5 and 5 hours and vary by task.
- The train split is one JSON file of rows. `--dataset-type` carries the `InstructTextTask` or `ChatTask` fields listed in [Dataset type](miner_text.md#dataset-type).

This is `--quant-spec` for `W2A16-asym-g64`:

```json
{"weight_bits": 2, "activation": "bf16", "group_size": 64, "symmetric": false,
 "scale_dtype": "bfloat16", "kv_cache_dtype": "bfloat16", "act_order": false}
```

### Environment variables

| Variable | Set on | Meaning |
| --- | --- | --- |
| `QUANT_SPEC` | fixed tasks | the same JSON as `--quant-spec` |
| `QUANT_TARGET` | every task | JSON: the reference loss and, on freeform, the loss budget and cap |
| `QUANT_CALIBRATION_PATH` | every task | path of the calibration file |
| `WANDB_MODE` | every task | `offline` |
| `WANDB_DIR`, `WANDB_CACHE_DIR`, `WANDB_ARTIFACT_DIR`, `WANDB_DATA_DIR`, `WANDB_CONFIG_DIR` | every task | `/app/checkpoints/wandb_logs/{task_id}_{hotkey}` |

### The target

Every task sets `QUANT_TARGET`.

| Field | Meaning |
| --- | --- |
| `reference_model` | the bf16 model you were given |
| `reference_loss` | its loss on the task's eval set (on the Affine task, `1 - reference_pass_rate`) |
| `reference_pass_rate` | Affine task only: the bf16 model's pass rate on the held-out questions |
| `reference_sku` | the GPU type that loss was measured on |
| `penalty_unit` | freeform only: `nats` when the task's budget is set in nats per token, as described under [Freeform](#freeform); `pass_rate` on the Affine task |
| `allowed_pass_rate_drop`, `pass_rate_test_confidence` | free Affine task only: you are out only when a paired per-question test against the bf16 model is `pass_rate_test_confidence` sure (0.99, one-sided) that your pass rate is more than `allowed_pass_rate_drop` below the bf16 model's |
| `min_pass_rate` | free Affine task only: `reference_pass_rate - allowed_pass_rate_drop`, a guide, not the rule: a pass rate somewhat below it can still qualify when the test cannot tell. `knee_loss`, `cap_loss` and `bar` are `1 - min_pass_rate`; there are no ratio or nats fields |
| `budget_nats`, `cap_nats` | freeform `nats` tasks only: the extra loss per token, over the reference loss, that is unpenalised (the budget) and above which an entry ranks behind every entry at or under it (the cap) |
| `penalty_curvature_nats` | freeform `nats` tasks only: curvature of the penalty, per nat squared |
| `knee_loss`, `cap_loss` | freeform only: the budget and the cap as absolute losses, `reference_loss + budget_nats` and `reference_loss + cap_nats` |
| `knee`, `cap`, `penalty_curvature` | freeform only: the same penalty written for the ratio `r = test_loss / reference_loss`, so that `S = total_bytes x exp(penalty_curvature x max(0, r - knee)^2)` and the cap at `r = cap` hold for this task's `reference_loss`. They are derived: `knee = 1 + budget_nats / reference_loss`, `cap = 1 + cap_nats / reference_loss`, `penalty_curvature = penalty_curvature_nats x reference_loss^2` |
| `bar_cap`, `bar` | freeform only: other names for the knee. `bar_cap` is `knee - 1` and `bar` is `knee_loss` |

A freeform task whose `penalty_unit` is `ratio` has no nats fields: its budget is a fraction of the reference loss, stated by `knee`, `cap` and `penalty_curvature` directly.

### The calibration set

The calibration set is tokenised rows, each with the bf16 input model's loss on it. Outside the Affine task, your input model has never trained on them: they are carved from the train side of the text task that trains it, continuous task included, and held out of that task's training. When the input is the text task's base model instead, which never trained on the task's data, the rows are carved from the train side of the compression task's own data. They are disjoint from your train split and from the scored set, and are never scored.

The file holds 100 to 1,000 rows. Every task sets `QUANT_CALIBRATION_PATH`, and every row carries the reference's loss, `null` for a row with no supervised token. On the Affine task the reference fields and every row's `reference_loss` are `null`.

On the Affine task the rows are maths questions from the same pool as the scored ones, never a scored question. Each row is the task's system prompt and a question, answered only by the gold answer as `\boxed{answer}`; those few tokens are the supervised ones. When graded, your model writes a long reasoning answer instead, so these rows show the prompts it sees, not the text it produces.

<details>
<summary>File format and how the rows are chosen</summary>

The file is one JSON document ([`QuantCalibrationSet`](../core/models/quant_models.py)):

| Field | Meaning |
| --- | --- |
| `task_id`, `eval_set_fingerprint` | identity of the set |
| `reference_model`, `reference_loss`, `reference_sku` | the model scored, its mean loss over the set, and the GPU type |
| `examples[].input_ids` | token ids |
| `examples[].labels` | same length, `-100` where masked; set as on the scored set (see [Evaluation](#evaluation)) |
| `examples[].reference_loss` | the reference's loss on that example; `null` for a row with no supervised token |

At least 250 rows are carved, at most 1,000 and at most 10% of train, aiming at about 50,000 supervised tokens. Over-long rows and rows equal to a scored example are then dropped ([`validator/tasks/datasets/constants.py`](../validator/tasks/datasets/constants.py), [`validator/tasks/requests.py`](../validator/tasks/requests.py)).

</details>

### General tasks

From the tournament of 11 January 2027, two of the seven tasks are general tasks: round 2 and boss task 1. A general task compresses a public base model on general web text. It does not use a model or data from the text tournament.

| | Round 2 | Boss task 1 |
| --- | --- | --- |
| Input model | one of the 1.5-4B models below | one of the 4-8.25B models below |
| Kind | drawn, like every task | drawn, like every task |
| Train rows | 8,192 rows of raw text | 8,192 rows of raw text |
| Calibration | 128 rows of 2,048 tokens | 128 rows of 2,048 tokens |
| Eval set | 512 rows of 2,048 tokens | 512 rows of 2,048 tokens |

Source: [`quant_general.py`](../validator/tournament/quant_general.py), [`general_corpus.py`](../validator/tasks/general_corpus.py), [`GENERAL_QUANT_MODELS`](../validator/tournament/constants.py).

**What your code receives.**

- `--model` is the base model itself, for example `Qwen/Qwen2.5-7B`. Nobody has fine-tuned it.
- `--dataset-type` names one column: `"field_instruction": "text"`, with `"field_output": null` and no input or system column. Each train row is `{"text": "..."}`: up to 10,000 characters of one document. There is no instruction and no answer, so treat the whole text as the sequence to model. A script that requires `field_output` fails the task.
- Calibration rows are windows of exactly 2,048 tokens: the BOS token, when the tokenizer has one, then 2,047 tokens of one document. `labels` equal `input_ids`, and the first position is never scored. These rows are longer than on other tasks, so size your batches for them.
- `--quant-spec`, `QUANT_TARGET`, the time budget and the output contract are those of the task's kind. Nothing else changes.

**The data.**

- The train rows come from one web corpus, FineWeb-Edu or FineWeb. The task's `ds` label names it.
- The eval set is half held-out documents of that corpus and half documents of a second corpus you get no train rows from, C4 or Wikipedia. Calibration is split the same way, the train corpus first.
- Train, calibration and eval rows are different documents, and near-copies between them are removed. Documents that overlap the usual WikiText-2 and C4 perplexity test sets are left out.
- Which documents a task draws is random, and each task and each replacement draws new ones. The eval set is never a public benchmark.

**How it is scored.** As every task of its kind: the mean per-token loss over the eval rows, and on a free task the bytes with the loss penalty. The loss is the natural-log perplexity the compression papers report, on a hidden set. `GET /tournament/{tournament_id}/details` shows a general task's two corpora in `general_primary_corpus` and `general_secondary_corpus`, and each scored entry's perplexity, `exp(test loss)`, by hotkey in `perplexities`. These fields are null on other tasks. `perplexities` is also null until an entry is scored and leaves out an entry whose loss is above 50, so use `general_primary_corpus` to tell a general task.

**The models.** A task's model is drawn per tournament and stays the same if the task is replaced.

- Round 2: `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3-1.7B-Base`, `ibm-granite/granite-3.3-2b-base`, `ibm-granite/granite-3.3-2b-instruct`, `unsloth/gemma-2-2b`, `unsloth/gemma-2-2b-it`, `HuggingFaceTB/SmolLM3-3B-Base`, `HuggingFaceTB/SmolLM3-3B`, `Qwen/Qwen2.5-3B`, `Qwen/Qwen2.5-3B-Instruct`, `unsloth/Llama-3.2-3B`, `unsloth/Llama-3.2-3B-Instruct`, `tiiuae/Falcon3-3B-Base`.
- Boss task 1: `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-4B`, `mistralai/Mistral-7B-v0.3`, `mistralai/Mistral-7B-Instruct-v0.3`, `allenai/OLMo-2-1124-7B`, `allenai/OLMo-2-1124-7B-Instruct`, `tiiuae/Falcon3-7B-Base`, `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-7B-Instruct`, `unsloth/Llama-3.1-8B`, `unsloth/Llama-3.1-8B-Instruct`, `ibm-granite/granite-3.3-8b-base`, `ibm-granite/granite-3.3-8b-instruct`, `Qwen/Qwen3-8B-Base`, `Qwen/Qwen3-8B`.
- A general task's model is drawn only for a kind it fits. Each kind has its own list of architectures ([`quant_shapes.py`](../validator/tasks/quant_shapes.py)): a GGUF task takes only the [GGUF architectures](#gguf), and a free task takes more architectures than the packed kinds (any listed one vLLM loads without remote code and scores like transformers in bf16) and does not require dimensions divisible by 128, since a free upload is decoded to bf16 before scoring.

**Rules that matter more here.** The models are public, so the [fair-play rules](miner.md#fair-play-and-review) on pre-computed weights apply with full force: no weights, deltas or per-model tables computed ahead of time, whatever their size, and no dataset shipped in the repository. The build lint in [Enrolment checks](#enrolment-checks) excludes an entry whose build could fetch anything that is not pinned.

### GPUs

The GPU count follows the input model's parameter count.

| Model size | GPUs |
| --- | --- |
| up to 4B | 1 |
| above 4B, up to 12B | 2 |

Source: [`get_tournament_gpu_requirement`](../validator/tournament/gpu_requirements.py).

## Output contract

Write your output to your output directory ([Paths](miner.md#paths)). Once your output passes the check below, the trainer uploads `quant_manifest.json` and exactly the files it lists, unmodified.

### Manifest

Write `quant_manifest.json` at the output root, last ([`QuantManifest`](../core/models/quant_artifact_models.py)):

```json
{
  "version": 1,
  "task_id": "<--task-id>",
  "track": "freeform",
  "files": [
    {"name": "weights.bin", "bytes": 1031204864},
    {"name": "meta.json", "bytes": 1412}
  ]
}
```

| Rule | Limit |
| --- | --- |
| `track` | `fixed` or `freeform`, matching the task type |
| `files` | 1 to 2,048 entries, unique relative paths, no `..`, not the manifest itself |
| Listed file | exists as a regular file with exactly the listed size |
| Unlisted files | deleted before upload |
| Total size, manifest included | at most 1.25 x the input model's bf16 bytes |
| File types | no symlinks, no exec bits, no forbidden suffix |

Source: [`check_quant_output`](../trainer/quant_upload_check.py), [`QUANT_ARTIFACT_FORBIDDEN_SUFFIXES`](../trainer/constants.py).

> [!IMPORTANT]
> A missing, invalid or rejected manifest is a training failure with no upload. This holds at the deadline too: the output is uploaded only if a valid manifest is in place when the container is killed.

<details>
<summary>Forbidden suffixes</summary>

`.py`, `.pyc`, `.pyo`, `.pyw`, `.so`, `.sh`, `.bash`, `.exe`, `.dll`, `.dylib`, `.wasm`, `.js`, `.jar`, `.class`, `.dockerfile`.

</details>

### Fixed track: the checkpoint

You are scored on the model the evaluator serves from your upload. Only `config.json` and the safetensors weights are read. The tokenizer is the input model's.

#### Fixed formats

A fixed task's format is one of these ([`LAUNCH_QUANT_FORMATS`](../core/models/quant_models.py)):

| Format | Weight bits | Group size | Symmetric |
| --- | --- | --- | --- |
| `W3A16-asym-g128` | 3 | 128 | no |
| `W3A16-sym-g128` | 3 | 128 | yes |
| `W2A16-asym-g128` | 2 | 128 | no |
| `W2A16-asym-g64` | 2 | 64 | no |
| `W2A16-sym-g64` | 2 | 64 | yes |
| `W2A16-asym-g32` | 2 | 32 | no |

Source: [`core/models/quant_models.py`](../core/models/quant_models.py), [`QUANT_EXPECTED_KERNEL_CLASSES`](../validator/evaluation/constants.py).

- The name reads `W<weight bits>A<activation bits>-<sym|asym>-g<group size>`. `A16` means bf16 activations.
- All six have integer weights, bf16 scales and bf16 activations, and run on vLLM's `HummingLinearKernel`.

#### Mixed precision

A mixed-precision task (`QUANT_SPEC` with `"kind": "mixed"`, [`QuantMixedSpec`](../core/models/quant_models.py)) lets you pick each linear layer's format, under a budget of average bits per weight.

- Each layer may take any integer format with 2, 3 or 4 weight bits, group size 32, 64 or 128, symmetric or asymmetric, and bf16 activations (18 formats). The budget is `max_bits_per_weight`: 2.5, 3.0 or 3.5.
- Average bits per weight = the stored bits of every quantised linear layer (`weight_packed` and `weight_zero_point` at 32 bits per word, `weight_scale` at 16 bits per value) divided by those layers' weight count (`out x in`). `weight_shape` is not counted. Embeddings and `lm_head` stay bf16 and are not counted.
- Example: 2-bit symmetric g128 is 2 + 16/128 = 2.125 bits per weight; 4-bit symmetric g128 is 4.125; 2-bit asymmetric g32 is 2.5625. On a 3.0 budget you could put about 44% of the weights in 4-bit symmetric g128 and the rest in 2-bit symmetric g128.
- Layers vLLM fuses share one format: `q_proj`, `k_proj` and `v_proj` of a layer, and `gate_proj` and `up_proj`. In linear-attention layers (the Affine model), `in_proj_qkv` and `in_proj_z` share one format, and so do `in_proj_b` and `in_proj_a`. Their `conv1d` is not a linear layer: leave it unquantised.
- Every linear layer is quantised. A bf16 linear layer is a scored fail.
- Over the budget, split fused layers, or a `config.json` that does not match the stored weights are scored fails, found from the shard headers before any GPU is used ([`check_mixed_submission`](../validator/evaluation/quant_structure.py), [`mixed_layer_formats`](../validator/evaluation/quant_config_check.py)).

**Config.** Any number of `config_groups`, each with one of the 18 formats in `weights` (as in the fixed-format block below) and `input_activations: null`. `targets` holds `"Linear"` (the default group; at most one group may use it) or exact layer names such as `model.layers.0.mlp.down_proj`, written without `.weight`, as the base model names them. `"re:"` patterns are not accepted. A layer takes the group that names it, else the `"Linear"` group. A name that is not a quantised linear layer, a layer named more than once, or a layer in no group with no `"Linear"` group is a scored fail. Use the names the base checkpoint stores: on most bases that is `q_proj`, `k_proj`, `v_proj`, `gate_proj` and `up_proj`, not vLLM's fused `qkv_proj` or `gate_up_proj`; a base that stores those fused (Phi-3) is named by its fused layers. A config may hold at most 64 groups. If your llm-compressor recipe used `"re:"` targets, `config.json` keeps them: replace each group's `targets` with the layer names it matched before you upload.

<details>
<summary>A mixed-precision <code>quantization_config</code>: every <code>down_proj</code> in 4-bit, the rest in 2-bit</summary>

```json
"quantization_config": {
  "quant_method": "compressed-tensors",
  "format": "pack-quantized",
  "ignore": ["lm_head"],
  "kv_cache_scheme": null,
  "config_groups": {
    "group_0": {
      "targets": ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj", "..."],
      "format": "pack-quantized",
      "weights": {"type": "int", "strategy": "group", "num_bits": 4, "group_size": 128,
                  "symmetric": true, "actorder": null, "scale_dtype": "torch.bfloat16"},
      "input_activations": null,
      "output_activations": null
    },
    "group_1": {
      "targets": ["Linear"],
      "format": "pack-quantized",
      "weights": {"type": "int", "strategy": "group", "num_bits": 2, "group_size": 64,
                  "symmetric": false, "actorder": null, "scale_dtype": "torch.bfloat16"},
      "input_activations": null,
      "output_activations": null
    }
  }
}
```

</details>

**Tensors.** Each linear layer has the tensors of its own format (table below). Everything else is as on a fixed-format task.

#### How kinds are drawn

Every task of every compression tournament draws its kind: the three rounds, then the four boss-round tasks, in that order ([`quant_kind_draw.py`](../validator/tournament/quant_kind_draw.py)).

| Kind | Track | What is drawn with it | Bit width |
| --- | --- | --- | --- |
| free | freeform | a [loss budget](#freeform) | none |
| fixed | fixed | one of the [fixed formats](#fixed-formats) | 2 or 3 |
| mixed | fixed | a [mixed-precision](#mixed-precision) budget | 2.5, 3.0 or 3.5 bits per weight |
| MLX | fixed | one of the [MLX formats](#mlx) | 2, 3 or 4 |
| GGUF | fixed | one of the [GGUF file types](#gguf) | 2, 3 or 4 |

- Kinds are drawn without replacement. The first five tasks (rounds 1-3 and boss tasks 1-2) are the five kinds, in a random order.
- Then the kinds are drawn again for boss tasks 3-4. From here on a task never takes a bit width the tournament has already used: after a 3-bit fixed task, a later MLX task is 2-bit or 4-bit. A kind with no width left is skipped.
- From the second draw on, whole bit widths are shared between fixed, MLX and GGUF (in the first draw two of them can have the same width). A GGUF file type counts as the whole width in its name: `Q3_K_M` and `IQ3_XXS` are both 3-bit. Each mixed-precision budget is a width of its own: mixed at 3.0 does not use up 3-bit.
- Free has no width and may come up twice. Each free task draws its own loss budget: one free task of every tournament has a budget of 0, and two free tasks of a tournament never have the same budget.
- The draw is seeded by the tournament, so a replaced task keeps the kind, format and budget of the task it replaces.
- A task built on a text task always compresses the model the text task passes in. Text tasks linked to compression draw only models at least one compression kind can use. If the drawn kind cannot handle the model (for example GGUF on an architecture GGUF does not cover), the task's kind is changed to one that can: a kind with the same bit width if there is one, else a width the tournament has not used, else free. The change is seeded by the tournament and task: a task created on the same model (a replacement included) gets the same kind. A task moved to another text model (its text task was replaced) keeps its kind when that kind fits the new model, so it can differ from the kind a task created on that model gets; otherwise it takes that kind. Read the kind from what your code receives, as above.
- Read the kind from what your code receives: `--task-type` is `QuantFreeformTask` for free and `QuantFixedTask` for every other kind, and `--quant-spec` carries `"kind": "mixed"`, `"kind": "mlx"` or `"kind": "gguf"` (a fixed format has no `kind` key).
- From 11 January 2027 the registration lint is enforced for every compression entry, whatever kinds its tasks draw: git dependencies pinned to a commit SHA and pip installs hash-pinned. A Dockerfile that installs `mlx` or `mlx_lm`, or clones and builds llama.cpp, must pin them the same way.

Source: [`QUANT_DRAW_KINDS`, `QUANT_KIND_DRAW_SLOTS`](../validator/tournament/constants.py), [`draw_quant_kinds`](../validator/tournament/quant_kind_draw.py).

**Config.** `config.json` is the input model's, with a `quantization_config` added that matches the spec. Configs are compared as the evaluator resolves them. Five keys may differ from the input model's: `quantization_config`, `transformers_version`, `_name_or_path`, `dtype` and `torch_dtype`. Any other changed, missing or added field is a scored fail ([`quant_config_check.py`](../validator/evaluation/quant_config_check.py)).

<details>
<summary>The <code>quantization_config</code> block for <code>W2A16-asym-g64</code></summary>

```json
"quantization_config": {
  "quant_method": "compressed-tensors",
  "format": "pack-quantized",
  "ignore": ["lm_head"],
  "kv_cache_scheme": null,
  "config_groups": {
    "group_0": {
      "targets": ["Linear"],
      "format": "pack-quantized",
      "weights": {"type": "int", "strategy": "group", "num_bits": 2, "group_size": 64,
                  "symmetric": false, "actorder": null, "scale_dtype": "torch.bfloat16"},
      "input_activations": null,
      "output_activations": null
    }
  }
}
```

`scale_dtype` may be `"torch.bfloat16"` or omitted. The other formats differ only in `num_bits`, `group_size` and `symmetric`.

</details>

With llm-compressor:

- `GPTQModifier` defaults to `actorder="static"`, which writes an `actorder` the config check rejects. Pass `actorder=None`.
- Save with `model.save_pretrained(path, save_compressed=True, quantization_format="pack-quantized")`. An `int-quantized` checkpoint (unpacked weights) fails the tensor check.
- If the input model ties its embeddings and stores no `lm_head.weight` (for example Gemma 2), llm-compressor still saves a separate `lm_head.weight`. Delete that tensor from your safetensors (and from `model.safetensors.index.json`) before uploading, or the tensor check fails it as an extra tensor.

**Tensors.** The tensors must be exactly the set the input model implies under the spec ([`expected_fixed_tensor_set`](../validator/evaluation/quant_structure.py)). Every 2-D `*.weight` except `embed_tokens` and `lm_head.weight` is replaced by:

| Tensor | dtype | Shape for a Linear `[out, in]` |
| --- | --- | --- |
| `weight_packed` | `I32` | `[out, ceil(in x bits / 32)]` |
| `weight_scale` | `BF16` | `[out, in / group_size]` |
| `weight_shape` | `I64` | `[2]` |
| `weight_zero_point` (asymmetric only) | `I32` | `[ceil(out x bits / 32), in / group_size]` |

- `weight_packed` is packed along the input dimension and `weight_zero_point` along the output dimension, so their shapes differ.
- Every other tensor is `BF16` at its input name and shape.
- Packing is dense: values form a contiguous bitstream across 32-bit words, with no padding bits.
- A symmetric format has no `weight_zero_point`.
- An extra tensor, a missing tensor or a different shape is a scored fail.
- `lm_head.weight` follows the input model:
  - The input model stores one and is not tied: keep it, as `BF16` at its shape.
  - The input model stores one and is tied: keeping it is optional, as `BF16` at the embedding's shape.
  - The input model stores none (tied, for example Gemma 2): your checkpoint must not have one. It counts as an extra tensor, a scored fail.
- After loading, every linear layer must be quantised with the spec's scheme (on a mixed-precision task, the format its config group gives it) and run the expected kernel ([`quant_vllm.py`](../validator/evaluation/quant_vllm.py)).

#### MLX

An MLX task (`QUANT_SPEC` with `"kind": "mlx"`, [`QuantMlxSpec`](../core/models/quant_models.py)) asks for the model in one Apple Silicon [MLX](https://github.com/ml-explore/mlx) format: MLX affine quantisation at one bit width and one group size for every quantised layer. You are ranked on loss, as on every fixed task. The `quantization_config`, tensor and kernel rules above are for the other fixed kinds; an MLX upload follows this section instead.

| Format | Bits | Group size | | Format | Bits | Group size | | Format | Bits | Group size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mlx-2bit-g32` | 2 | 32 | | `mlx-3bit-g32` | 3 | 32 | | `mlx-4bit-g32` | 4 | 32 |
| `mlx-2bit-g64` | 2 | 64 | | `mlx-3bit-g64` | 3 | 64 | | `mlx-4bit-g64` | 4 | 64 |
| `mlx-2bit-g128` | 2 | 128 | | `mlx-3bit-g128` | 3 | 128 | | `mlx-4bit-g128` | 4 | 128 |

This is `--quant-spec` for `mlx-4bit-g64`:

```json
{"kind": "mlx", "bits": 4, "group_size": 64, "mode": "affine"}
```

**What you upload.** An MLX checkpoint, as `mlx_lm.convert -q --q-bits <bits> --q-group-size <group size>` saves it: safetensors weights under the input model's own tensor names, and a `config.json`. Listed in the manifest with `"track": "fixed"`.

**Tensors.** A quantised layer stores three tensors in place of its `[out, in]` float `weight`, as `mlx.core.quantize` writes them:

| Tensor | dtype | Shape | Content |
| --- | --- | --- | --- |
| `<layer>.weight` | uint32 | `[out, in x bits / 32]` | the quantised values, packed |
| `<layer>.scales` | float16 or bfloat16 | `[out, in / group size]` | one scale per group |
| `<layer>.biases` | same as `scales` | `[out, in / group size]` | one bias per group |

- A group is `group size` consecutive weights of one row. The weights of a group are `scales x q + biases`, with `q` the stored value, 0 to `2^bits - 1`.
- Packing is MLX's: each row is one little-endian bitstream, value `j` in bits `j x bits` to `(j + 1) x bits`. Bit 0 is the lowest bit of the row's first uint32. A 3-bit value can straddle two words.
- Every linear layer (2-D weight) other than the token embedding and `lm_head` must be quantised in the task's format.
- The token embedding and `lm_head` may be quantised in the task's format, as `mlx_lm.convert` does by default, or left float. Nothing may be quantised at another bit width or group size.
- Every other tensor of the input model (norms, biases) is stored float16 or bfloat16 with its own name and shape. Nothing else is stored. On an input model with tied embeddings, `lm_head` may be left out; a stored one is not used.
- The weights are `model.safetensors`, or shards listed in `model.safetensors.index.json`, as mlx_lm saves them. Every safetensors file sits at the top level of the repository, and all of them are read. File names use only letters, digits, `.`, `_` and `-`.
- Qwen3.5 text input models (`model_type` `qwen3_5_text`, for example Affine-I-9B) may also be uploaded in mlx_lm's own Qwen3.5 layout, which is what `mlx_lm.convert` saves for them. Names may sit under `language_model.`, each linear-attention `conv1d.weight` is `[C, K, 1]` instead of `[C, 1, K]`, and the norm weights mlx_lm shifts are stored + 1.0. These are `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm` and the final `model.norm`. mlx_lm reads a checkpoint as its own layout when every `conv1d.weight` ends in a dimension of 1, and the evaluator follows the same rule, moving the axis back and taking the 1.0 off before scoring. Mixing the two conv layouts is a scored fail. mlx_lm has no `qwen3_5_text` model, so convert a copy of the input model with `model_type` set to `qwen3_5`, or set it in your `config.json` so the upload loads on a Mac.

**Config.** `config.json` must hold `"quantization": {"group_size": <group size>, "bits": <bits>}`. `"mode": "affine"` may be added. No per-layer entries. If `quantization_config` is present (mlx_lm writes it), it must be the same block. The model is scored under the input model's own config and tokenizer, so nothing else in your `config.json` is read.

**How it is scored.** The evaluator has no Macs. It checks the layout above exactly, first from the file headers before any GPU is used and again on the downloaded files ([`quant_mlx.py`](../validator/evaluation/quant_mlx.py)). It then rebuilds every quantised weight as `scales x q + biases` in float32, stores the model bf16, and scores that model in vLLM on the same test rows and with the same loss as every other task ([`quant_mlx_decode.py`](../validator/evaluation/quant_mlx_decode.py)). Float tensors are cast to bf16, so store them bf16 if float16 rounding matters to you. A wrong layout, config or file is a [scored fail](#scored-fail-or-infrastructure-error).

- Granite input models: stock `mlx_lm.convert` keeps Granite's `o_proj`, `down_proj` and `lm_head` at 8-bit, group 64, which is another format and a scored fail. Pass your own `quant_predicate` (or write the tensors yourself) so every quantised layer uses the task's format.
- You do not need MLX to write the format. Any code that writes these tensors passes; `mlx.core.quantize` and `mlx_lm.convert` are the reference.
- The scales and biases are yours to choose: the check is on the layout, the score is on the loss.

#### GGUF

A GGUF task (`QUANT_SPEC` with `"kind": "gguf"`, [`QuantGgufSpec`](../core/models/quant_models.py)) asks for the model as one [llama.cpp](https://github.com/ggml-org/llama.cpp) GGUF file in one named file type. You are ranked on loss, as on every fixed task (on the Affine task, on pass rate: see below). The `quantization_config`, tensor and kernel rules above are for the other fixed kinds; a GGUF upload follows this section instead.

| Format | Width | | Format | Width | | Format | Width |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gguf-Q2_K` | 2 | | `gguf-Q3_K_M` | 3 | | `gguf-Q4_K_M` | 4 |
| `gguf-IQ2_XXS` | 2 | | `gguf-IQ3_XXS` | 3 | | `gguf-IQ4_XS` | 4 |
| `gguf-IQ2_XS` | 2 | | `gguf-IQ3_XS` | 3 | | | |
| `gguf-IQ2_S` | 2 | | `gguf-IQ3_S` | 3 | | | |
| `gguf-IQ2_M` | 2 | | `gguf-IQ3_M` | 3 | | | |

This is `--quant-spec` for `gguf-Q4_K_M`:

```json
{"kind": "gguf", "file_type": "Q4_K_M"}
```

**What you upload.** One `.gguf` file at the top level of the repository, as `llama-quantize --imatrix <file> <f32 or f16 gguf> <out> <file type>` writes it. Listed in the manifest with `"track": "fixed"`. No `config.json` is needed: the file carries its own. The file name uses only letters, digits, `.`, `_` and `-`.

**The file type fixes every tensor's type.** llama.cpp does not store a file type at one width: `Q4_K_M` keeps most weights `Q4_K` and gives some attention and feed-forward tensors `Q6_K`, and each file type has its own such rule. The task holds every tensor to the type `llama-quantize` gives it for the task's file type:

- at the llama.cpp commit in [`QUANT_LLAMA_CPP_COMMIT`](../validator/evaluation/constants.py), which is also the build that scores you. Older builds visit the layers in name order (`blk.10` before `blk.2`), so they give a few `attn_v` and `ffn_down` tensors other types, and such a file fails;
- run with an importance matrix. This matters for `IQ3_XXS` and `IQ4_XS` only, where the layout without one spends more bits on some tensors;
- with no `--tensor-type`, `--output-tensor-type`, `--token-embedding-type`, `--pure` or `--keep-split` options.

A tensor with more bits than that, fewer bits, or left float is a [scored fail](#scored-fail-or-infrastructure-error), whatever `general.file_type` says. Tensors `llama-quantize` leaves float (norms, biases, one-dimensional tensors) stay F32, F16 or BF16.

**The rest of the file.**

- GGUF version 3, little-endian, one file (not split), `general.file_type` set to the task's file type.
- The model's sizes in the metadata are the input model's: block count, embedding length, feed-forward length, head counts, and a token list as long as its vocabulary. `token_embd.weight` has the input model's shape.
- `general.architecture` is what `convert_hf_to_gguf.py` makes of the input model: `llama` (Llama, Mistral), `qwen2`, `qwen3`, `gemma2`, `gemma3`, `smollm3`, `olmo2`, `exaone4`, `phi3` (Phi-3, Phi-4-mini), `granite` or `qwen35` (Qwen 3.5 text models, `Qwen3_5ForCausalLM`). Other input models, and ones with experts, biases a plain decoder of their architecture does not have, or a rope scaling llama.cpp does not carry over for their architecture (linear, plus llama3 for Llama, Mistral, Qwen, Gemma, EXAONE 4 and Granite; for Phi-3 only long rope), are not given GGUF tasks. Neither are OLMo-2 or EXAONE 4 models with sliding-window layers, a tied OLMo-2 model, a SmolLM3 model whose rope-free layers are not every fourth, or a Qwen 3.5 model with a rope other than the default interleaved one, an ungated attention output, Gated DeltaNet key and value heads of different widths, or a layer pattern that is not every `full_attention_interval`-th layer full attention.
- Metadata keys are only `general.`, `tokenizer.`, `quantize.`, `split.` and the `<architecture>.` keys a conversion of that architecture writes (Granite's four scales only for `granite`, the long-rope keys only for `phi3`, an array only for SmolLM3's `attention.rope_pattern` and Qwen 3.5's `rope.dimension_sections` and `attention.recurrent_layers`, both held to the input model's values). A value the input model's `config.json` fixes (rope base and dimensions, norm epsilon, head size, sliding window, softcaps, rope scaling, Granite's scales) must be the input model's. These must be stated: Gemma's sliding window (and Gemma 3's local rope base, `gemma2`'s two softcaps); for `smollm3`, `olmo2`, `exaone4`, `phi3` and `granite` the rope base and rope scaling; for `phi3` the rope dimensions and the long-rope original context and attention factor; for `granite` its attention, embedding, residual and logit scales; for `qwen35` the norm epsilon, rope base, rope dimensions and sections, and the five `ssm.` sizes. A `qwen35` file is converted with or without the input model's MTP block (`--no-mtp`): its `block_count` is the input model's layers, or those plus `mtp_num_hidden_layers` with `nextn_predict_layers` stating them. Either way it holds no tensor of an MTP layer (the input model's checkpoint has none).
- Only the tensors a conversion of the input model has: no extra biases or norms (OLMo-2 and EXAONE 4 have no `attn_norm` or `ffn_norm`), and `output.weight` present when the input model does not tie its output to its embeddings. `rope_freqs.weight` is there exactly when the input model has llama3 rope scaling, and Phi-3's `rope_factors_long.weight` and `rope_factors_short.weight` exactly when it has long rope. For a tied input model, `output.weight` is allowed only if the input model's checkpoint stores `lm_head.weight` (never for Gemma, and never on the Affine task, whose decoded model ties its head to the embeddings), and it may be left out.
- At most 4 KiB after the last tensor ([`QUANT_GGUF_TRAILING_BYTES`](../validator/evaluation/constants.py), room for alignment padding), and no larger than a file of this type can need.
- A header of at most 64 MiB.
- `tokenizer.ggml.model` is `llama` or `gpt2` (what a conversion writes) and no token appears twice in `tokenizer.ggml.tokens`. A file that makes llama.cpp abort or crash while loading or scoring it is a scored fail.

**How it is scored.** The check above is made first from the file's header, before any GPU is used, and again on the downloaded file ([`quant_gguf.py`](../validator/evaluation/quant_gguf.py)). The file is then loaded in llama.cpp with every layer on the GPU and scored on the same test rows, as the same token ids, with the same loss as every other task ([`quant_llamacpp.py`](../validator/evaluation/quant_llamacpp.py)). The tokenizer inside your file is not used: the rows are tokenised by the validator with the input model's tokenizer. The chat template is not used for scoring (llama.cpp parses it when it loads the file, so a template it cannot parse fails the load), and metadata beyond the rules above is not read.

- The values are yours to choose: the check is on the layout, the score is on the loss. Any code that writes the block formats passes; `llama-quantize` is the reference for which tensor gets which type.
- Convert from the input model with llama.cpp's `convert_hf_to_gguf.py` at the pinned commit, so tensor names and metadata are what llama.cpp expects. A file llama.cpp cannot load is a scored fail.
- The bf16 reference of the task is scored in vLLM, as on every task. Every submission of a GGUF task is scored in llama.cpp, so you are compared with the other entries on one engine (on the Affine task every entry is decoded instead, below).
- On the Affine task ([The Affine task](#the-affine-task)) a GGUF task is graded on generations, not loss, and your file is not run in llama.cpp. It is held to the same check first, then decoded: every tensor is dequantised as llama.cpp reads it (gguf-py at the pinned commit, in float32, rounded to bf16 once) and put back under the input model's tensor names and layout, undoing what `convert_hf_to_gguf.py` changed (the rotary permutation, norm offsets, joined tensors, Qwen 3.5's `A_log` and value-head order). The decoded model, under the input model's own `config.json` and tokenizer, generates in vLLM with exactly the prompts, settings, seeds, time limit and grading of every other Affine entry ([`quant_gguf_decode.py`](../validator/evaluation/quant_gguf_decode.py)). A file whose tensors are not a conversion of the input model is a scored fail. Metadata, the tokenizer and chat template in your file and `rope_freqs` are not read.

### Freeform track: artifact and decoder

A freeform submission is the artifact your training job uploads, plus the `decoder/` directory of your repo at the pinned commit. The decoder runs on freeform tasks only, and turns the artifact into the input model's tensors in bf16. The artifact's file names and format are yours.

The decoder is snapshotted at enrolment and that snapshot is what runs. It runs on the trainer after your upload, in two phases:

| Phase | Command | Sees |
| --- | --- | --- |
| build (optional) | `/bin/sh /decoder/build.sh` | `/decoder` read-only, `/build` writable. `gcc`, `g++` and `make` are available |
| run | `python /decoder/decode.py /artifact /output` | `/artifact`, `/decoder` and `/build` read-only, `/output` writable. No compiler |

| Limit | Value |
| --- | --- |
| Decoder size after xz | 1,048,576 bytes |
| Decoder size extracted | 64 MiB |
| Wall clock | 900 s per phase |
| CPUs | 16, on the job's own cores (all of them if the job has fewer) |
| Memory | run: 2.5 x the input model's bf16 bytes, at least 8 GiB. Build: 8 GiB |
| Processes | 256 |
| Writable scratch | 1 GiB at `/tmp`. The root filesystem is read-only |
| GPU, network, base model | none |
| Environment | `HOME=/tmp`, and the thread-pool variables (`OMP_NUM_THREADS` and the others in the [miner guide](miner.md)) set to the CPU count |

Source: [`core/constants/quant.py`](../core/constants/quant.py), [`sandbox.py`](../trainer/quant_decode/sandbox.py), [`quant-decoder-run.dockerfile`](../ops/docker/quant-decoder-run.dockerfile).

- The run image is Python 3.11 with `numpy` 2.1.3, `safetensors` 0.4.5, `zstandard` 0.23.0, CPU `torch` 2.5.1, and the `zstd` and `xz` binaries.
- `/output` must hold only top-level `*.safetensors` files, and optionally `model.safetensors.index.json`. Together they carry exactly the input model's tensor names and shapes, all `BF16`, all finite ([`output_check.py`](../trainer/quant_decode/output_check.py)).
- A decoder fault does not fail the training job. It is a scored fail on the task.
- Decoding time does not come out of your training budget.

Two policy rules apply to the decoder, on top of the shared ones in [Fair play and review](miner.md#fair-play-and-review):

- Counted bytes only: the decoder rebuilds the model from the artifact and decoder bytes alone.
- Deterministic decode: the decoder gives the same output on every run.

<details>
<summary>What is published</summary>

- The validator holds your decoder snapshot. The champion's is published with its code after the tournament. No other snapshot is published.
- A repository confirmed as a duplicate submission is published whole ([Publication](miner.md#publication)), its `decoder/` directory included.
- The decoded bf16 models of boss-round freeform entries are published as public model repos.

</details>

Sandbox internals: [`trainer/quant_decode/README.md`](../trainer/quant_decode/README.md).

### Enrolment checks

Enrolment adds a decoder check to the shared checks in [Entering a tournament](miner.md#entering-a-tournament). It is made at your pinned commit for every entry, whatever tasks the tournament draws ([`decoder_snapshot.py`](../validator/tournament/decoder_snapshot.py)). Failing it excludes you from the tournament.

- `decoder/decode.py` exists as a regular file.
- `decoder/` holds no symlinks or hardlinks.
- The decoder is inside the two size limits above.
- Immutable dependencies ([`registration_lint.py`](../validator/tournament/registration_lint.py)): hash-pinned pip installs and git pinned to a full SHA. Downloads from untrusted URLs carry a checksum. Base images are pinned by digest unless they come from a trusted publisher namespace. A build that fails any of these is not enrolled.

<details>
<summary>Checks that log and do not exclude</summary>

- Files over 1,000,000 bytes in your repository are listed for manual review, at enrolment and before every job.

</details>

## Scoring

Every loss is compared with the reference, the bf16 input model scored on the same GPU type as your entry. Fixed entries are ranked by `r = test_loss / reference_loss`; freeform entries by their extra loss `test_loss - reference_loss`, in nats per token. Rank key: [`quant_rank_key`](../validator/scoring/quant_ranking.py).

### Evaluation

| Property | Value |
| --- | --- |
| Engine | vLLM 0.31.0 on an H100 (SXM or PCIe) |
| Held-out split | the held-out split of the text task whose model you compress: `min(10% of rows, 1,000)` |
| Held-out split, continuous-model tasks | up to 1,000 rows sampled from the given test split |
| Tokenisation | once, with the input model's tokenizer, so every entry and the reference see identical token ids |
| Scored tokens, chat rows | exactly the tokens the text eval scores, axolotl's `chat_template` rule ([`axolotl_chat_labels`](../validator/evaluation/axolotl_chat_labels.py)): each assistant turn's content, plus the first eos when it is at most 3 tokens after it. On a tokenizer whose eos is `<|endoftext|>` the turn end `<|im_end|>` and the last turn's empty `<think>` block are not scored. On templates that decorate only the last assistant turn (Qwen3), each earlier assistant turn's span is shifted by the decoration's length, as in the text eval |
| Loss | mean over examples of each example's mean token loss |
| Long examples | over 4,096 tokens, or at or over the model's context length, are dropped, not truncated |

Source: [`evaluators/quant.py`](../validator/evaluation/evaluators/quant.py), [`validator/tasks/requests.py`](../validator/tasks/requests.py), [`quant_eval_set.py`](../validator/tasks/quant_eval_set.py), [`quant_loss.py`](../validator/evaluation/quant_loss.py).

### Freeform

```text
extra = test_loss - reference_loss                  # nats per token
S = total_bytes x exp(penalty_curvature_nats x max(0, extra - budget_nats)^2)
```

Entries with `extra` at or under `cap_nats` rank first, by lowest effective size `S`, then by `extra`. Entries over the cap rank after all of them, by lower `extra`. Scored fails rank last.

Each task carries its own `budget_nats`, `cap_nats` and `penalty_curvature_nats`, pinned at creation and published in `QUANT_TARGET`; read them from there, never hard-code them. A budget of 0.04 nats means the compressed model's perplexity is at most about 4% above the reference's.

From the tournament of 21 December 2026 (tournaments created on or after `QUANT_NATS_SAMPLED_BUDGET_EFFECTIVE_FROM`), every freeform task draws its budget from 0, 0.01, 0.02, 0.03, 0.04 and 0.05 nats per token ([`quant_nats_budget.py`](../validator/tournament/quant_nats_budget.py)). Every tournament has at least one task at 0, on any freeform slot including the boss round; the others are drawn at random, and a replacement task keeps the budget of the task it replaces. The cap is twice the budget (0.01 for a budget of 0), and the curvature is set so an entry right at the cap pays ln P = 4, a multiplier of x54.6, at every budget ([`nats_penalty_for_budget`](../validator/tasks/models.py)):

| `budget_nats` | `cap_nats` | `penalty_curvature_nats` |
| --- | --- | --- |
| 0 | 0.01 | 40000 |
| 0.01 | 0.02 | 40000 |
| 0.02 | 0.04 | 10000 |
| 0.03 | 0.06 | 4444.444444 |
| 0.04 | 0.08 | 2500 |
| 0.05 | 0.10 | 1600 |

At a budget of 0 every bit of extra loss is penalised. Earlier nats tournaments use a budget of 0.04, a cap of 0.08 and a curvature of 2500 on every task ([`validator/scoring/constants.py`](../validator/scoring/constants.py)).

<details>
<summary>The multiplier at sample values of <code>extra - budget_nats</code>, at a curvature of 2500 (budget 0.04)</summary>

| `extra - budget_nats` | Multiplier on bytes |
| --- | --- |
| at or under 0 | x1.000 |
| 0.010 | x1.284 |
| 0.020 | x2.72 |
| 0.030 | x9.5 |
| 0.040 | x54.6 |
| above `cap_nats - budget_nats` | behind every entry at or under the cap |

At a budget of 0.04 and a cap of 0.08, `extra - budget_nats = 0.040` is the cap.

</details>

`total_bytes` is the size of every file in the Hugging Face repo your output is uploaded to, plus the size of your decoder after xz. The repo holds `quant_manifest.json`, the files it lists and any file Hugging Face adds, such as `.gitattributes`. All of them count ([`artifact_bytes_from_hub`](../validator/evaluation/quant_artifacts.py)).

The decoder is measured as the `git archive` of `decoder/` at your pinned commit. To reproduce that number:

```bash
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
git archive --format=tar <commit> decoder/ | xz -9 -T1 --format=xz --check=crc64 -c | wc -c
```

### Fixed

Entries rank by `r`, lowest first. Scored fails rank last. There is no knee, cap or byte count.

### Scored fail or infrastructure error

A submission the evaluator cannot score is a scored fail and ranks last: a wrong layout or config, a model that fails to load or decode, a non-finite loss. A failed training job is a training failure, which ranks below a scored fail. Which failures are retried and never scored is in [Whose fault an evaluation failure is](../validator/evaluation/README.md#whose-fault-an-evaluation-failure-is).

## The crown

The crown rule is in [The boss and the crown](miner.md#the-boss-and-the-crown). This table says what a win is on a compression task and which value the two sides are compared on.

| Track | Compared on | Win |
| --- | --- | --- |
| Freeform | the effective size `S` in [Freeform](#freeform), lower is better | an `S` at least 3% lower |
| Fixed | the normalised loss `r` in [Scoring](#scoring), lower is better | an `r` at least 1% lower, and a pass on the [paired per-example test](../validator/tournament/README.md#the-paired-per-example-test) against the boss |

- A scored fail, a failed training job, or a freeform entry over the cap is no valid result.
- Freeform: one byte fewer than the boss is better than the boss, and equal bytes are level with it.
- Fixed: the paired test only decides whether a result is a win. A result that is not a win is placed on `r` alone, whether the test was failed or the per-example losses could not be paired.

Source: [`QUANT_FREEFORM_BOSS_BYTE_MARGIN`, `QUANT_FIXED_BOSS_MIN_IMPROVEMENT`](../validator/tournament/constants.py), [`crown.py: freeform_head_to_head`, `fixed_head_to_head`](../validator/tournament/crown.py).

## Local testing

No script in `ops/examples/training` runs a compression task. The decoder can be run in the sandbox the trainer uses, built from this repository. Run these from its root:

```bash
docker build -f ops/docker/quant-decoder-run.dockerfile -t gradientsio/quant-decoder-run:pinned .
docker build -f ops/docker/quant-decoder-build.dockerfile -t gradientsio/quant-decoder-build:pinned .

SANDBOX="--rm --network none --read-only --tmpfs /tmp:size=1g -e HOME=/tmp \
  --user $(id -u):$(id -g) --cap-drop ALL --security-opt no-new-privileges \
  --cpus 16 --pids-limit 256"

# Build phase. Skip it when decoder/ has no build.sh.
timeout 900 docker run $SANDBOX --memory 8g \
  -v "$DECODER:/decoder:ro" -v "$BUILD:/build" \
  gradientsio/quant-decoder-build:pinned /bin/sh /decoder/build.sh

# Run phase.
timeout 900 docker run $SANDBOX --memory "$MEMORY" \
  -v "$ARTIFACT:/artifact:ro" -v "$DECODER:/decoder:ro" -v "$BUILD:/build:ro" -v "$OUTPUT:/output" \
  gradientsio/quant-decoder-run:pinned python /decoder/decode.py /artifact /output
```

| Variable | Value |
| --- | --- |
| `DECODER` | absolute path of your repository's `decoder/` directory |
| `ARTIFACT` | absolute path of a directory holding the files your job uploads |
| `BUILD`, `OUTPUT` | absolute paths of two empty directories your user can write. `BUILD` is mounted in the run phase with or without a `build.sh` |
| `MEMORY` | 2.5 x the input model's bf16 bytes, as a number of bytes, and at least `8g` |

Source: [`build_phase_spec`, `run_phase_spec`](../trainer/quant_decode/sandbox.py).

Then check two things by hand:

- `$OUTPUT` meets the output rule in [Freeform track: artifact and decoder](#freeform-track-artifact-and-decoder).
- The decoder's counted size, with the `git archive | xz` command in [Freeform](#freeform).

## Checklist

- [ ] Your repository holds `ops/docker/standalone-text-trainer.dockerfile` at your pinned commit.
- [ ] `decoder/decode.py` exists at your pinned commit, with no symlinks or hardlinks, inside both size limits.
- [ ] The entrypoint accepts the shared arguments and the compression arguments, `--quant-spec` among them.
- [ ] Both task types are handled: `QuantFixedTask`, `QuantFreeformTask`.
- [ ] Your code reads `QUANT_TARGET` and `QUANT_CALIBRATION_PATH`, which every compression task sets.
- [ ] A complete output and `quant_manifest.json` are in your output directory before the deadline.
- [ ] Fixed: the input model's `config.json` with `quantization_config` added, and the exact tensor set for the format in `--quant-spec`.
- [ ] Every kind of `--quant-spec` is handled: a fixed format, `"kind": "mixed"`, `"kind": "mlx"` and `"kind": "gguf"`. Any round can draw any kind, round 3 (the Affine task) included.
- [ ] MLX: an MLX checkpoint in the task's bits and group size, with `quantization: {group_size, bits}` in `config.json`.
- [ ] GGUF: one `.gguf` file in the task's file type, every tensor in the type `llama-quantize` gives it.
- [ ] General tasks: raw-text rows (`field_output` is `null`, the text is in the `text` column), a base model as `--model`, and 2,048-token calibration rows are handled.
- [ ] The build passes the lint: hash-pinned pip, git pinned to a full SHA, checksummed downloads, pinned base images.
- [ ] Freeform: `decode.py` writes only top-level bf16 `*.safetensors` with the input model's names and shapes, inside the sandbox limits.
- [ ] The repository meets the shared rules in [Training repository](miner.md#training-repository) and [Fair play and review](miner.md#fair-play-and-review).
