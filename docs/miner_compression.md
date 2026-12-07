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
| Tracks | fixed: a checkpoint in a prescribed format, loaded as it is. Freeform: any bytes, which your `decoder/` expands to bf16 |
| Rounds | three, one task each: freeform, fixed, freeform |
| Boss round | four tasks: two freeform, two fixed |
| Task score | fixed: loss, lower is better. Freeform: total bytes with a penalty on loss, lower is better |

## Rounds

The models you compress come from a text tournament. They are the models its defending champion, the text boss, trains: one in each of its three rounds and one on its [continuous task](miner_text.md#the-boss-round).

Each round is one task. Every miner in the round, and the boss, compresses the same input model at the same time.

| Round | Track | Input model | Advance |
| --- | --- | --- | --- |
| R1 | freeform | text boss's round-1 model | top 8 |
| R2 | fixed | text boss's round-2 model | top 4, then the viability cut |
| R3 | freeform | text boss's round-3 model | top 1 |

Source: [`QUANT_ROUND_PLAN`](../validator/tournament/constants.py), [`round_results.py`](../validator/tournament/round_results.py).

Every fixed task draws its format from the [fixed formats](#fixed-formats). See [How formats are drawn](#how-formats-are-drawn).

- The input models have the sizes in the [text guide](miner_text.md#rounds), 1-8B in all. A compression tournament takes all its tasks from one text tournament: an active one, else one completed in the last 7 days. Until one is available it waits.
- Advancement uses average rank over every round played so far, ranked among the surviving miners.
- With fewer miners than slots, all advance.
- Viability cut: the miners that advance from round 2 are checked against every possible round-3 ranking. A miner that no ranking could place first or joint first on average rank is dropped. Round 3 can therefore have fewer miners than advanced from round 2.
- The miner that advances from round 3 is the challenger.

<details>
<summary>Ranking details</summary>

- A [scored fail](#scored-fail-or-infrastructure-error) counts as played and ranks last on that task.
- A miner missing a result in any round sorts below every miner with a result in all rounds.
- Ties on average rank are broken as in [Advancing](miner.md#advancing).
- If the text boss produced no usable model (its run failed, or its output is not a full model), the task uses that text task's base model.

</details>

## The boss round

The challenger and the boss meet on four tasks. Both compress the same input model on each.

| Task | Track | Input model | Format |
| --- | --- | --- | --- |
| 1 | freeform | text boss's round-2 model | yours |
| 2 | fixed | text boss's round-3 model | drawn |
| 3 | freeform | text boss's continuous model | yours |
| 4 | fixed | text boss's continuous model | drawn |

Source: [`FINAL_ROUND_QUANT_TASK_DISTRIBUTION`](../validator/tournament/constants.py), [`seed_tasks.py`](../validator/tournament/seed_tasks.py).

- The boss trains its four entries in the boss round, alongside the challenger.
- Each fixed task draws one of the [fixed formats](#fixed-formats). Both players get the same format on a task. The two fixed tasks get different formats.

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

The 4-bit float formats add `weight_type` (`"nvfp4"` or `"mxfp4"`). Integer formats leave it out, and it means `"int"` when absent. This is `--quant-spec` for `NVFP4A16-g16`:

```json
{"weight_bits": 4, "weight_type": "nvfp4", "activation": "bf16", "group_size": 16, "symmetric": true,
 "scale_dtype": "float8_e4m3fn", "kv_cache_dtype": "bfloat16", "act_order": false}
```

`MXFP4A16-g32` has `"weight_type": "mxfp4"`, `"group_size": 32` and `"scale_dtype": "float8_e8m0fnu"`. Every field is listed per format in [Fixed formats](#fixed-formats).

### Environment variables

| Variable | Set on | Meaning |
| --- | --- | --- |
| `QUANT_SPEC` | fixed tasks | the same JSON as `--quant-spec` |
| `QUANT_TARGET` | every task | JSON: the reference loss and, on freeform, the knee and cap |
| `QUANT_CALIBRATION_PATH` | every task | path of the calibration file |
| `WANDB_MODE` | every task | `offline` |
| `WANDB_DIR`, `WANDB_CACHE_DIR`, `WANDB_ARTIFACT_DIR`, `WANDB_DATA_DIR`, `WANDB_CONFIG_DIR` | every task | `/app/checkpoints/wandb_logs/{task_id}_{hotkey}` |

### The target

Every task sets `QUANT_TARGET`.

| Field | Meaning |
| --- | --- |
| `reference_model` | the bf16 model you were given |
| `reference_loss` | its loss on the task's eval set |
| `reference_sku` | the GPU type that loss was measured on |
| `knee`, `cap` | freeform only, as ratios of the reference loss: bytes are unpenalised up to the knee, and an entry above the cap ranks behind every entry at or under it |
| `knee_loss`, `cap_loss` | freeform only: the same two as absolute losses |
| `penalty_curvature` | freeform only: curvature of the penalty |
| `bar_cap`, `bar` | freeform only: other names for the knee. `bar_cap` is `knee - 1` and `bar` is `knee_loss` |

### The calibration set

The calibration set is tokenised rows, each with the bf16 input model's loss on it. Your input model has never trained on them: they are carved from the train side of the text task that trains it, continuous task included, and held out of that task's training. When the input is the text task's base model instead, which never trained on the task's data, the rows are carved from the train side of the compression task's own data. They are disjoint from your train split and from the scored set, and are never scored.

The file holds 100 to 1,000 rows. Every task sets `QUANT_CALIBRATION_PATH`, and every row carries the reference's loss, `null` for a row with no supervised token.

<details>
<summary>File format and how the rows are chosen</summary>

The file is one JSON document ([`QuantCalibrationSet`](../core/models/quant_models.py)):

| Field | Meaning |
| --- | --- |
| `task_id`, `eval_set_fingerprint` | identity of the set |
| `reference_model`, `reference_loss`, `reference_sku` | the model scored, its mean loss over the set, and the GPU type |
| `examples[].input_ids` | token ids |
| `examples[].labels` | same length, `-100` where masked |
| `examples[].reference_loss` | the reference's loss on that example; `null` for a row with no supervised token |

At least 250 rows are carved, at most 1,000 and at most 10% of train, aiming at about 50,000 supervised tokens. Over-long rows and rows equal to a scored example are then dropped ([`validator/tasks/datasets/constants.py`](../validator/tasks/datasets/constants.py), [`validator/tasks/requests.py`](../validator/tasks/requests.py)).

</details>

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

| Format | Weights | Group | Symmetric | Activations | Scales | Kernel on H100 |
| --- | --- | --- | --- | --- | --- | --- |
| `W3A16-asym-g128` | 3-bit int | 128 | no | bf16 | bf16 | `HummingLinearKernel` |
| `W3A16-sym-g128` | 3-bit int | 128 | yes | bf16 | bf16 | `HummingLinearKernel` |
| `W2A16-asym-g128` | 2-bit int | 128 | no | bf16 | bf16 | `HummingLinearKernel` |
| `W2A16-asym-g64` | 2-bit int | 64 | no | bf16 | bf16 | `HummingLinearKernel` |
| `W2A16-sym-g64` | 2-bit int | 64 | yes | bf16 | bf16 | `HummingLinearKernel` |
| `W2A16-asym-g32` | 2-bit int | 32 | no | bf16 | bf16 | `HummingLinearKernel` |
| `NVFP4A16-g16` | 4-bit float (E2M1) | 16 | yes | bf16 | FP8 E4M3, plus one F32 scale per layer | `MarlinNvFp4LinearKernel` |
| `MXFP4A16-g32` | 4-bit float (E2M1) | 32 | yes | bf16 | E8M0, stored as `U8` | `MarlinMxFp4LinearKernel` |

Source: [`core/models/quant_models.py`](../core/models/quant_models.py), [`QUANT_EXPECTED_KERNEL_CLASSES`](../validator/evaluation/constants.py).

- Integer names read `W<weight bits>A<activation bits>-<sym|asym>-g<group size>`. `A16` means bf16 activations.
- Float names read `<NVFP4|MXFP4>A16-g<group size>`. Their activations stay bf16: on H100 both run weight-only.

#### How formats are drawn

- Every fixed task, in every round and in the boss round, draws its format at random from the list above.
- A tournament has three fixed tasks: round 2 and the two fixed boss-round tasks. They get three different formats: one 2-bit, one 3-bit and one 4-bit float. Which task gets which is random.
- The draw is seeded by the tournament, so a replaced task keeps the format of the task it replaces.

Source: [`QUANT_FIXED_FORMAT_SLOTS`](../validator/tournament/constants.py), [`quant_slot_format`](../validator/tournament/task_creator.py).

#### Config

`config.json` is the input model's, with a `quantization_config` added that matches the spec. Configs are compared as the evaluator resolves them. Five keys may differ from the input model's: `quantization_config`, `transformers_version`, `_name_or_path`, `dtype` and `torch_dtype`. Any other changed, missing or added field is a scored fail ([`quant_config_check.py`](../validator/evaluation/quant_config_check.py)).

`quantization_config` must have:

- `quant_method` `"compressed-tensors"`, `ignore` `["lm_head"]`, `kv_cache_scheme` `null`, and no `sparsity_config` or `transform_config`.
- `format` (top level, and on the group when the group states one): `"pack-quantized"` for integer formats, `"nvfp4-pack-quantized"` for NVFP4, `"mxfp4-pack-quantized"` for MXFP4.
- Exactly one config group, with `targets` `["Linear"]` and `output_activations` `null`.
- `weights` as in the table below, with `actorder` `null`.
- `input_activations` `null`.

| Format | `type` | `strategy` | `num_bits` | `group_size` | `symmetric` | `scale_dtype` (or omitted) |
| --- | --- | --- | --- | --- | --- | --- |
| Integer formats | `"int"` | `"group"` | the format's bits | the format's group | the format's symmetry | `"torch.bfloat16"` |
| `NVFP4A16-g16` | `"float"` | `"tensor_group"` | 4 | 16 | `true` | `"torch.float8_e4m3fn"` |
| `MXFP4A16-g32` | `"float"` | `"group"` | 4 | 32 | `true` | `"torch.uint8"` |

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

A symmetric format such as `W2A16-sym-g64` differs only in `"symmetric": true`.

</details>

<details>
<summary>The <code>quantization_config</code> block for <code>NVFP4A16-g16</code></summary>

```json
"quantization_config": {
  "quant_method": "compressed-tensors",
  "format": "nvfp4-pack-quantized",
  "ignore": ["lm_head"],
  "kv_cache_scheme": null,
  "config_groups": {
    "group_0": {
      "targets": ["Linear"],
      "format": "nvfp4-pack-quantized",
      "weights": {"type": "float", "strategy": "tensor_group", "num_bits": 4, "group_size": 16,
                  "symmetric": true, "actorder": null, "scale_dtype": "torch.float8_e4m3fn"},
      "input_activations": null,
      "output_activations": null
    }
  }
}
```

</details>

<details>
<summary>The <code>quantization_config</code> block for <code>MXFP4A16-g32</code></summary>

```json
"quantization_config": {
  "quant_method": "compressed-tensors",
  "format": "mxfp4-pack-quantized",
  "ignore": ["lm_head"],
  "kv_cache_scheme": null,
  "config_groups": {
    "group_0": {
      "targets": ["Linear"],
      "format": "mxfp4-pack-quantized",
      "weights": {"type": "float", "strategy": "group", "num_bits": 4, "group_size": 32,
                  "symmetric": true, "actorder": null, "scale_dtype": "torch.uint8"},
      "input_activations": null,
      "output_activations": null
    }
  }
}
```

</details>

With llm-compressor:

- `GPTQModifier` defaults to `actorder="static"`, which writes an `actorder` the config check rejects. Pass `actorder=None`.
- Save with `model.save_pretrained(path, save_compressed=True, quantization_format="pack-quantized")` for an integer format. An `int-quantized` checkpoint (unpacked weights) fails the tensor check.

#### Tensors

The tensors must be exactly the set the input model implies under the spec ([`expected_fixed_tensor_set`](../validator/evaluation/quant_structure.py)). Every 2-D `*.weight` except `embed_tokens` and `lm_head.weight` is replaced by the tensors below, named `<module>.<tensor>`. The layouts are the ones vLLM 0.31.0 reads for compressed-tensors 0.17.0, the versions in the evaluator image.

Integer formats (`pack-quantized`), for a Linear `[out, in]`:

| Tensor | dtype | Shape |
| --- | --- | --- |
| `weight_packed` | `I32` | `[out, ceil(in x bits / 32)]` |
| `weight_scale` | `BF16` | `[out, in / group_size]` |
| `weight_shape` | `I64` | `[2]` |
| `weight_zero_point` (asymmetric only) | `I32` | `[ceil(out x bits / 32), in / group_size]` |

- `weight_packed` is packed along the input dimension and `weight_zero_point` along the output dimension, so their shapes differ.
- Packing is dense: values form a contiguous bitstream across 32-bit words, with no padding bits.
- A symmetric format has no `weight_zero_point`.

4-bit float formats, for a Linear `[out, in]`:

| Tensor | `NVFP4A16-g16` | `MXFP4A16-g32` |
| --- | --- | --- |
| `weight_packed` | `U8` `[out, in / 2]` | `U8` `[out, in / 2]` |
| `weight_scale` | `F8_E4M3` `[out, in / 16]` | `U8` `[out, in / 32]` |
| `weight_global_scale` | `F32` `[1]` | none |

- `weight_packed` holds two E2M1 values per byte, along the input dimension.
- MXFP4 scales are E8M0 exponents, stored as `U8`.
- NVFP4 dequantises a group as `value x weight_scale / weight_global_scale`, the compressed-tensors convention: `weight_global_scale` is a divisor.
- vLLM runs q/k/v of a block as one layer, and gate/up as one layer. For NVFP4 it uses one global scale for each fused layer, the largest of the parts. Parts saved with different global scales lose accuracy, so give them the same one.
- There is no `weight_shape`, `weight_zero_point` or `input_global_scale`.

For every format:

- Every other tensor is `BF16` at its input name and shape.
- An extra tensor, a missing tensor or a different dtype or shape is a scored fail.
- When the input model ties `lm_head.weight` to the embedding, a stored `lm_head.weight` is optional, as `BF16` at the embedding's shape.

#### How a submission is checked

| Check | When | What it requires |
| --- | --- | --- |
| Tensors ([`quant_structure.py`](../validator/evaluation/quant_structure.py)) | before any GPU, from the safetensors headers | the exact tensor set above |
| Config ([`quant_config_check.py`](../validator/evaluation/quant_config_check.py)) | before loading | the `quantization_config` above, every other field the input model's |
| Layers ([`quant_vllm.py`](../validator/evaluation/quant_vllm.py)) | after loading | every linear layer loaded with the format's weight type, bits, group size, symmetry and activations, on the format's kernel in [Fixed formats](#fixed-formats) |

Failing any of them is a scored fail.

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

<details>
<summary>Checks that log and do not exclude</summary>

- Immutable dependencies ([`registration_lint.py`](../validator/tournament/registration_lint.py)): hash-pinned pip installs and git pinned to a full SHA. Downloads from untrusted URLs carry a checksum. Base images are pinned by digest unless they come from a trusted publisher namespace. `QUANT_REGISTRATION_LINT_ENFORCE` is `False`, so a violation is logged and the miner is enrolled.
- Files over 1,000,000 bytes in your repository are listed for manual review, at enrolment and before every job.

</details>

## Scoring

Losses are normalised: `r = test_loss / reference_loss`. The reference is the bf16 input model, scored on the same GPU type as your entry. Rank key: [`quant_rank_key`](../validator/scoring/quant_ranking.py).

### Evaluation

| Property | Value |
| --- | --- |
| Engine | vLLM 0.31.0 on an H100 (SXM or PCIe) |
| Held-out split | the held-out split of the text task whose model you compress: `min(10% of rows, 1,000)` |
| Held-out split, continuous-model tasks | up to 1,000 rows sampled from the given test split |
| Tokenisation | once, with the input model's tokenizer, so every entry and the reference see identical token ids |
| Loss | mean over examples of each example's mean token loss |
| Long examples | over 4,096 tokens, or at or over the model's context length, are dropped, not truncated |

Source: [`evaluators/quant.py`](../validator/evaluation/evaluators/quant.py), [`validator/tasks/requests.py`](../validator/tasks/requests.py), [`quant_eval_set.py`](../validator/tasks/quant_eval_set.py), [`quant_loss.py`](../validator/evaluation/quant_loss.py).

### Freeform

```text
S = total_bytes x exp(penalty_curvature x max(0, r - knee)^2)
```

Entries at or under the cap rank first, by lowest effective size `S`, then by `r`. Entries over the cap rank after all of them, by lower `r`. Scored fails rank last.

The knee (1.04), cap (1.08) and curvature (2500) are in [`validator/scoring/constants.py`](../validator/scoring/constants.py). They are pinned on each task at creation and published in `QUANT_TARGET`.

<details>
<summary>The multiplier at sample values of <code>r</code></summary>

| `r` | Multiplier on bytes |
| --- | --- |
| at or under 1.040 | x1.000 |
| 1.050 | x1.284 |
| 1.060 | x2.72 |
| 1.070 | x9.5 |
| 1.080 | x54.6 |
| above 1.080 | behind every entry at or under the cap |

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
- [ ] Freeform: `decode.py` writes only top-level bf16 `*.safetensors` with the input model's names and shapes, inside the sandbox limits.
- [ ] The repository meets the shared rules in [Training repository](miner.md#training-repository) and [Fair play and review](miner.md#fair-play-and-review).
