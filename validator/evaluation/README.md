# Validator evaluation

Evaluation of trained submissions: dispatch to remote GPUs, the evaluators, model checks and result processing.

## Contents

| Path | Purpose |
| --- | --- |
| `evaluators/` | Evaluator entrypoints, one per task type. |
| `comfy_workflows/` | Location for ComfyUI workflow templates. |
| `basilica.py` | Basilica backend: deploys an evaluator, polls its result, retries and cleans up. |
| `basilica_deployments.py` | Deployment health checks, deletion and the runner source a deployment starts. |
| `axolotl_chat_labels.py` | Compression chat labels: a port of the axolotl `chat_template` labelling the text eval uses. Pydantic only. |
| `chat_labels.py` | The chat labelling rule copied verbatim into the miner repos (`scripts/chat_labels.py`), and the chat role mapping. Standard library and pydantic only. |
| `chat_templates.py` | Chat template resolution by name, and the tokenizer adapter for `chat_labels` and `axolotl_chat_labels`. |
| `common.py` | Shared text evaluation helpers: model and tokenizer loading, parameter counts. Re-exports the eval-set fingerprint. |
| `constants.py` | Evaluation constants: GPU SKUs, engine settings, deployment timings and container env. |
| `dataset_configs.py` | Picks a dataset's default config name. |
| `dataset_utils.py` | Builds the placeholder train dataset an evaluation run needs. |
| `db_utils.py` | Evaluation helpers that need the database. |
| `denoising_mse.py` | Shared flow-prediction cases and the L2 error for image evaluation. |
| `docker_evaluation.py` | Remote evaluation dispatch per task type, and presigned URLs for decoded models. |
| `errors.py` | Failure classes, `is_infra_error` and `describe_error`. Standard library only. |
| `evaluation_logging.py` | Evaluation step logging, cleaning of relayed deployment logs, and the progress lines every evaluator writes and the ops dashboard parses: `Eval progress [<stage>]: <done>/<total> (<pct>%), elapsed <s>s, ETA <s>s` (`ETA ?` when unknown) with an optional `, running <metric>=<value>`, and `Evaluating model <k>/<n>: <repo>`. Standard library only. |
| `fingerprint.py` | The eval-set fingerprint. Standard library only. |
| `grpo_generation.py` | GRPO absolute scoring inputs and outputs: test rows, prompt rendering, seeds, the reasoning split. No torch or vLLM. |
| `grpo_loops.py` | The GRPO loop rule on generated token ids. Standard library and pydantic only. |
| `grpo_rewards.py` | Reward function loading, calling and grading shared by both GRPO evaluators. No torch or vLLM. |
| `grpo_scoring.py` | GRPO absolute scoring: the score, the per-prompt vector, the Affine task's combined score and the fingerprint. No torch or vLLM. |
| `grpo_vllm.py` | vLLM sampler for GRPO absolute scoring. Imported only in the GRPO evaluator image. |
| `ifeval/` | The Affine task's IFEval part: google/IFEval's 541 prompts and lm-eval's IFEval grader, vendored (licences in the file headers), and `grading.py`, which loads, grades and summarises. |
| `image_artifacts.py` | Pinned model artifact loading and atomic result writing for image evaluation. |
| `image_denoising.py` | Prediction evaluation on the shared test cases. |
| `image_encoder.py` | Deterministic float32 VAE encoding. |
| `image_flow_adapter.py` | Per-family image encoders and the flow and LoRA contracts. |
| `image_io.py` | Image loading, resizing and base64 helpers. |
| `image_test_data.py` | Deterministic test image loading and preparation. |
| `local_evaluation.py` | Evaluation in Docker on local GPUs. |
| `model_checks.py` | Whether a model is a finetune of its base, and LoRA checks. |
| `models.py` | Payload models of the evaluation runtimes. |
| `notifications.py` | Alerts for evaluation exceptions. |
| `quant_artifacts.py` | Artifact byte count from the hub, and the sha256-verified decoded freeform model. |
| `quant_config_check.py` | Fixed-track check of a checkpoint's `config.json` against the spec and the input model. |
| `quant_gpu.py` | Prints the evaluation GPU as `QuantEvalGpu` JSON. Runs as a subprocess in the scorer image. |
| `quant_loss.py` | Test loss from prompt logprobs, the eval-set fingerprint and the kernel check. No torch or vLLM. |
| `quant_mlx.py` | MLX tasks: the exact layout check of an MLX checkpoint (tensors and `config.json`), from headers. |
| `quant_mlx_decode.py` | MLX tasks: unpacks and dequantises an MLX checkpoint to a bf16 model dir, which the evaluator scores in vLLM. |
| `quant_structure.py` | Fixed-track structural pre-check from hub metadata, before any GPU is used. |
| `quant_vllm.py` | vLLM prompt-logprob engine and the per-layer spec and kernel check. Imported only in the scorer image. |
| `reconcile.py` | Reconciles live deployments with GPU reservations. |
| `remote.py` | Selects the remote backend from `EVAL_BACKEND`. |
| `remote_runner.py` | HTTP wrapper that runs inside a remote evaluator container and serves `/result`. |
| `result_processing.py` | Converts raw evaluator output into result models. |
| `runpod.py` | Runpod backend, implemented as dstack services. |
| `runtime.py` | Process stop and deployment health wait helpers. |
| `utils.py` | Re-exports of commonly used evaluation helpers. |

## GRPO absolute scoring

`run_evaluation_basilica_text(..., absolute_scoring=True)` and `local_evaluation.run_evaluation_docker_grpo(..., absolute_scoring=True)` score each GRPO repo on its own with `evaluators/grpo_absolute.py` on `GRPO_EVALUATOR_DOCKER_IMAGE`. Without the flag, GRPO tasks go to the within-batch evaluator (`evaluators/grpo.py`), whose scores are normalised across the repos of a batch. A task whose dataset type has rollout or SFT columns (`grpo_requires_absolute_scoring`, `validator/tasks/models.py`) is always scored absolutely, flag or not; the within-batch functions and `evaluators/grpo.py` refuse it.

| Rule | Detail |
| --- | --- |
| Self-test | Before any model is loaded, the weights are checked (finite, none negative, a sum above 0), every reward function is validated on the first test rows, and the first row is graded in a worker process on its prompt and on `""`. A failure exits the container non-zero. |
| Model | A submission is a LoRA adapter or full weights. A LoRA, fetched at the repo's listed commit, is merged into the original model on disk and the merged directory is served. Before the engine starts, the weights are checked: every tensor the original model has is present, with its shape, and finite. Weights are safetensors only. The tokenizer, chat template and stop tokens are the original model's. |
| Prompt | The chat template on the task's `system_prompt` (when set) and the prompt, with a generation prompt and thinking on. Without a template: system prompt, a blank line, prompt. |
| Hardware | `GRPO_EVAL_GPU_COUNT` (2) GPUs of the H100 family (`GRPO_EVAL_GPU_MODELS`, SXM or PCIe, neither preferred), so the wall-time limits below hold. The GPUs are used data parallel: one full vLLM engine per GPU (`evaluators/grpo_engine_shard.py`, tensor parallel size 1), with the test rows dealt round-robin between them and all of a row's samples on one engine (`shard_requests`). The first engine to fail stops the others. Prefix caching is off (`GRPO_VLLM_ENABLE_PREFIX_CACHING`): the samples share only their prompt, and on this model's architecture the cache costs throughput and KV-cache space. |
| Samples | `GRPO_EVAL_SAMPLES_PER_PROMPT` (4) per prompt, temperature 1.0, top-p 0.95, top-k 20, at most `GRPO_EVAL_MAX_NEW_TOKENS` (32,768) new tokens, one seed per sample (`GRPO_EVAL_SEED_RULE`, keyed by the task id). |
| Loop rule | A sample is stopped, and scores 0, as soon as the same `GRPO_EVAL_LOOP_NGRAM_TOKENS`-token (48) sequence has appeared `GRPO_EVAL_LOOP_REPEATS` (10) times in its output; occurrences may overlap (`grpo_loops.py`). The rule reads the generated token ids only, so it stops a given sample at the same place on any GPU and in any batch. A stopped sample is not graded. The rule is part of the generation settings, so it is in the eval-set fingerprint. |
| Timeouts | The generation of one repo (model download, LoRA merge, engine load and every sample) has a time limit of `GRPO_EVAL_GENERATION_TIMEOUT_SECONDS` (12,600 s, 3.5 h) from the start of its generation subprocess, the same wall-clock moment for every engine (`deadline_unix`). At the limit each engine aborts its unfinished samples, which score 0 like a sample stopped by the loop rule; the finished samples are graded as usual and the per-prompt vector keeps one entry per prompt in row order. The number unfinished is logged and reported (`unfinished_rate`). An engine that finished no sample by the limit is an evaluation error, as is a generation process still running `GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS` (300 s) after it: that one gets SIGTERM, on which it kills its engine processes (each in a process group of its own, with its engine-core child), then SIGKILL to its whole process group after `GRPO_EVAL_STOP_GRACE_SECONDS`. That leaves `GRPO_EVAL_GENERATION_TIMEOUT_MARGIN_SECONDS` (25 min) of the 4 h backend limits (`EVAL_RUNPOD_MAX_DURATION_SECONDS`, `EVAL_BASILICA_TIMEOUT`) for pod start, download, the self-test and grading. On 2x H100 PCIe, 500 prompts x 4 samples at the 32k cap took 9,610 s for the untrained model (48% of samples capped) and 3,620 s for a trained one. An Affine compression task's evaluation (the quant evaluator's grade mode) has a 4 h generation limit instead (`AFFINE_QUANT_GENERATION_TIMEOUT_SECONDS`, 14,400 s), because a quantised model generates more slowly than bf16, and backend limits to match (`AFFINE_QUANT_EVAL_MAX_DURATION_SECONDS`: the limit, the kill grace and the margin). Grading has its own wall-clock bound, `GRPO_EVAL_GRADING_TIMEOUT_SECONDS`. |
| Graded text | The text after the last `</think>`, or the whole sample when it has none: the content service's rule for the training rollouts, which the math reward function also applies itself. A sample cut off while reasoning is graded on its whole text, so a `\boxed{}` written in unfinished reasoning counts. |
| Sample score | The weighted mean of the task's rewards: sum of (weight / sum of weights) x reward, each raw reward clipped to [0, 1] first. Both are the same for every repo on a task, so no comparison changes; clipping loses the signal of a function whose rewards fall mostly outside [0, 1]. Functions run in the main thread of at most `GRPO_EVAL_MAX_GRADING_PROCESSES` worker processes. |
| `eval_loss` | The mean sample score. Higher is better. On the Affine task, see [IFEval on the Affine task](#ifeval-on-the-affine-task). |
| `per_example_losses` | 1 - each prompt's mean sample score. Always emitted. On the Affine task, see below. |
| `final_raw_rewards`, `final_weighted_rewards`, `weights` | Per function, under the keys the within-batch evaluator writes: the mean unclipped raw reward, the mean normalised-weight x clipped reward (these sum to `eval_loss`), and the weight as the task gives it. |
| `eval_set_fingerprint` | Reward function source hashes and weights, the generation settings, the system prompt, the chat template hash and every row's prompt and raw extra data. |
| `grpo` | `GrpoEvalReport`: prompts, samples per prompt, the capped rate (samples that stopped at the token cap), `loop_rate` (samples stopped by the loop rule), `unfinished_rate` (samples unfinished at the time limit), `capped_while_thinking_rate` (samples that hit the cap with no `</think>`), the clipped-reward rate and the generation settings. |
| Base model | `GRPO_SCORE_BASE_MODEL=1` also scores the original model, under `GRPO_BASE_REFERENCE_RESULT_KEY`. The dispatcher does not set it. |

| Outcome | Handling |
| --- | --- |
| A reward function raises, or returns the wrong number of rewards or a non-finite one, while grading a repo | Evaluation error (`EvaluationInfraError`): the task's function, not the submission. Re-queued up to `MAX_EVAL_INFRA_ATTEMPTS`, then held for a human; never a zero score |
| Weights that cannot be normalised, or a function that fails the self-test | The container exits non-zero before any model is loaded |
| An unusable submission (the hub refuses the repo, its config does not parse, its context is shorter than the evaluation needs, its safetensors are missing or corrupt, or its shapes, dtypes or quantization conflict with the original model), a LoRA that will not load onto or merge into the original model, weights that fail the pre-engine check (every tensor the original model has, present, with its shape, and finite), or a model that is not a fine-tune and will not start | The repo's failed evaluation (`RepoEvaluationFailed`) |
| A fine-tune that passed those checks but will not start in the engine, or a test prompt longer than the original model's context | Evaluation error (`EvaluationInfraError`) |
| Loading the original model or saving the merged one fails (a full disk, a hub outage) | Evaluation error (`EvaluationInfraError`) |
| A sample that ends for any reason other than a stop token or the token cap (an engine error or abort) | Evaluation error (`EvaluationInfraError`) |
| A grading worker that dies, or grading that runs past its wall-clock bound | Evaluation error (`EvaluationInfraError`) |
| A failed deployment, a missing result, a result without the vector, the fingerprint or the `grpo` report, a hub outage, a generation error, an engine that finished no sample by the time limit, a generation process killed past it | Evaluation error (`EvaluationInfraError`) |

The task-type string the backends see is `GRPO_ABSOLUTE_EVAL_TASK_TYPE`, so Runpod runs the repos in parallel.

A change to the generation settings, the token cap, the seed rule, a task's reward functions or, on the Affine task, the IFEval data, weight or grader version changes the eval-set fingerprint, so results scored before and after it do not pair. Such changes are deployed only between tournaments, and with no GRPO evaluation in flight.

### IFEval on the Affine task

`scoring/tasks.py: evaluation_dataset_type` sets `GrpoDatasetType.ifeval_weight` to `IFEVAL_WEIGHT` (0.5) for an Affine GRPO task (`tournament/affine_tasks.is_affine_task` and `GrpoTask`; never the Affine compression task) created at or after `AFFINE_TASK_IFEVAL_AND_PRIZE_EFFECTIVE_FROM` (2027-01-04, `scoring/constants.py`) and for no other; the training request never carries it. Unset, the dataset type, the result and the fingerprint are what they are without IFEval. Set, the score is the Affine data score plus 0.005 × the IFEval score in points (prompt-level strict, 0-100), so it lies in [0, 1.5]:

| Rule | Detail |
| --- | --- |
| Data | `ifeval/ifeval_input_data.jsonl`, google/IFEval at `IFEVAL_DATA_REVISION`, checked against `IFEVAL_DATA_SHA256` whenever it is loaded. Nothing is fetched at evaluation time. |
| Generation | The 541 prompts follow the task's in the same generation job (`GrpoGenerationJob.system_prompts`): same engines, settings, seed rule (rows 500-1040), loop rule and time limit, but no system prompt. |
| Grading | lm-eval 0.4.13's IFEval grader, vendored, on the text after the last `</think>` (the graded-text rule above), strict and loose, in `run_in_workers` worker processes bounded by `IFEVAL_GRADING_TIMEOUT_SECONDS`, with `Eval progress [grpo ifeval grading]` lines (checked every `GRPO_EVAL_GRADING_PROGRESS_LOG_SECONDS`, written at most every `EVAL_PROGRESS_LOG_SECONDS`, the last at N/N). langdetect is seeded with 0 and `random` with the prompt key, so an answer always grades the same. A looped, unfinished or capped sample (one that stopped at the token cap, with or without `</think>`) is not graded and fails every instruction, strict and loose; a sample without `</think>` that finished normally (a non-thinking model) is graded on its whole text. The self-test (and the image build) grades a known answer. |
| Score | `combine_affine_ifeval`: A + `IFEVAL_WEIGHT` × I, where A is the mean sample score on the task's prompts and I prompt-level strict accuracy (a sample scores 1 when it follows all its prompt's instructions; the mean over samples, then prompts). |
| Vector | 500 + 541 entries, N their total: (N / 500) × each Affine prompt's loss, then `IFEVAL_WEIGHT` × (N / 541) × each IFEval prompt's loss (1 - its mean strict score). Its mean is 1.5 - the score, so a paired mean gap is exactly a gap in the score, and the GRPO crown rule applies unchanged. |
| Report | `grpo.ifeval` (`GrpoIfevalReport`): the Affine score, IFEval prompt-level strict and loose, instruction-level strict and loose, what IFEval added, the weight, the IFEval samples' capped, loop and unfinished rates, the data sha256 and `IFEVAL_GRADER_VERSION`. The other `grpo` fields and the reward breakdowns describe the task's own prompts. |
| Fingerprint | Adds the data sha256, the weight and `IFEVAL_GRADER_VERSION` (grader and combine rule), so results with and without IFEval, or under another weight or grader, never pair. |

## Compression evaluation path

A compression task is scored through vLLM. The serving kernel decides the loss.

| Rule | Detail |
| --- | --- |
| Loss per example | `quant_loss.example_loss` turns prompt logprobs into shifted cross-entropy. A supervised first token is dropped. |
| `eval_loss` | The flat mean over examples, one value per example. |
| One deployment per submission | Each deployment scores one repo. |
| Scorer imports | `evaluators/quant.py` and `single_quant.py` import neither `common.py` nor `core.logging`. |

### Fixed track checks

A fixed-track submission passes three checks. Failing any is a scored fail.

| Check | When | What it requires |
| --- | --- | --- |
| Structure (`quant_structure`) | Before any GPU | The tensor set (name, dtype, shape) equals what the base model implies under the spec. Hub metadata only. |
| Config (`quant_config_check`) | Before loading | `quantization_config` describes exactly the spec, and every other field equals the input model's. |
| Layers (`quant_vllm`) | After loading | Every linear layer is quantised to the spec and runs a kernel in `QUANT_EXPECTED_KERNEL_CLASSES`. |

The contract a checkpoint must meet is in [Fixed track: the checkpoint](../../docs/miner_compression.md#fixed-track-the-checkpoint).

An MLX task (`QuantMlxSpec`) is a fixed-track task vLLM cannot load, so it takes two steps of its own in place of those three. Both pre-check and evaluator are dispatched by the task's kind (`_STRUCTURAL_CHECKS` in `validator/scoring/tasks.py`, `LOCAL_DECODERS` in `evaluators/quant.py`).

| Check | When | What it requires |
| --- | --- | --- |
| Layout (`quant_mlx`) | Before any GPU, and again on the downloaded files | The upload is the base model in the task's one MLX format: packed `weight`, `scales` and `biases` per quantised layer, and `quantization: {group_size, bits}` in `config.json`. |
| Decode (`quant_mlx_decode`) | In the evaluator, before loading | Every quantised weight is rebuilt as `scales x q + biases` and stored bf16 under the input model's config. vLLM scores that model on the same rows as any bf16 model. |

<details>
<summary>Config check internals</summary>

- Both configs are compared as vLLM resolves them (`quant_vllm.resolved_model_config`). A key missing on one side is a difference.
- Only `CONFIG_KEYS_FREE_TO_DIFFER` may differ: `quantization_config`, `transformers_version`, `_name_or_path`, `dtype` and `torch_dtype`.
- The input model's config failing to resolve is an evaluation error. The submission's failing to resolve is a scored fail.
- The layer check covers `LinearBase` layers, so it covers dense base models.

</details>

### What reaches the engine

| Track | Loaded from | Read from the submission |
| --- | --- | --- |
| Fixed | The miner's Hugging Face repo | Weights (safetensors only) and `config.json` (HF format only). |
| Freeform | The decoded bf16 model in object storage | Nothing. The model dir is rebuilt from the base model's config and tokenizer plus the decoded shards. |

On both tracks the tokenizer is the input model's, prompts enter as token ids, and `generation_config.json` supplies no sampling defaults (`QUANT_VLLM_*` in `constants.py`). Miner code never runs at scoring time.

### Freeform decoded models

1. The trainer decode job uploads bf16 safetensors and `index.json`, written last, under `quant-decoded/<task_id>/<hotkey>/`.
2. `decoded_model_urls_for` presigns each complete prefix. Each deployment receives only its repo's URLs in `DECODED_MODEL_URLS`.
3. The evaluator downloads the shards the index lists and checks each by byte count and sha256.

| Situation | Outcome |
| --- | --- |
| A shard fails its byte count or sha256 | Scored fail |
| A download fails | Evaluation error |
| No complete prefix exists | Tournament task: deferred, returned to `pending`, not counted. Other freeform tasks: evaluation error. The repo is not sent to a GPU. |

`artifact_bytes` is measured by the validator from the Hugging Face repo. Every file counts.

> [!IMPORTANT]
> Decoded models are materialised under `TMPDIR` in the scorer image. `TMPDIR` must point at a disk-backed path, because a tmpfs holds the whole model in RAM.

## Whose fault an evaluation failure is

Only a verdict on the repo is scored against the miner. `errors.py` defines the classes.

For compression tasks, and GRPO tasks that require absolute scoring (`evaluation_errors_are_never_the_miners`, `validator/tasks/models.py`):

| Outcome | Examples | Handling |
| --- | --- | --- |
| Scored fail | `quant_failure` (config mismatch, load error, failed layer check, malformed `config.json`), a non-finite loss, the hub answering that the repo does not exist | Scored against the entry |
| Evaluation error (`EvaluationInfraError`) | See the list below | Re-queued, counted per row, never scored |
| Deployment never ready (`DeploymentNotReadyError`) | A pod that does not become healthy | Re-queued and counted |
| Capacity wait (`EvaluationCapacityUnavailable`) | No GPU available | Re-queued, not counted |
| Decode outcome pending | A freeform tournament row whose decode has not settled, or settled with no decoded model in object storage | Deferred: returned to `pending`, not counted |

Evaluation errors on a compression task:

- A deployment that fails or times out.
- A results file without the repo's entry, or an `{"evaluation_error": ...}` entry.
- An error string the evaluator reports for the repo.
- The hub, object storage or the database failing.
- A missing decoded model, or a missing reference model on a common-input task.
- Any exception out of the evaluation call.

For an absolutely scored GRPO task, the scored fail is the evaluator's `RepoEvaluationFailed` (see "GRPO absolute scoring") and the hub answering that the repo does not exist.

On a compression seed task that no round has attached, an evaluation error goes to the seed-time retry in `validator/lifecycle/boss_seed_eval.py`, not to the counted path.

For other text tasks and image tasks:

| Outcome | Handling |
| --- | --- |
| Any per-repo error in the results: an evaluator error report, an `evaluation_error` entry or a missing result | Scored as a failure, with `Evaluation failed: ...` |
| Any failure of the hub repo lookup | Scored as a failure, with `Model repo not found on HuggingFace` |
| Any `EvaluationRetryableError` | Re-queued, not counted |
| Any other exception out of the evaluation call | Alert, and the rows are marked `failure` |

`is_infra_error` recognises transport errors, timeouts and HTTP 5xx, 408 and 429 anywhere in an exception's cause chain. It labels the alert and lets an evaluator report a hub or network failure as `{"evaluation_error": "<Type>: <message>"}`. `describe_error` adds the exception type to every message.

### Counted errors and the hold

`validator/lifecycle/eval_infra_errors.py` handles counted errors.

| Step | Behaviour |
| --- | --- |
| Each error | The row returns to `pending` and `evaluations.infra_error_attempts` increases. The first error alerts. |
| Backoff | A re-queued row is not dispatched for `EVAL_INFRA_REQUEUE_BACKOFF_SECONDS` (10 minutes). |
| At `MAX_EVAL_INFRA_ATTEMPTS` (3) | The row is held in `evaluation_status='infra_held'`. It is never dispatched or scored, and the task does not finalise. |
| While held | The alert carries the SQL to re-queue or fail the rows and repeats every `EVAL_INFRA_HELD_REMINDER_SECONDS` (4 hours). |

Only rows in `pending` or `evaluating` are counted. Settled rows are never reopened.

## Compression eval GPU SKUs

A compression entry is scored on the H100 family. Both SKUs are allowed and neither is preferred, so a task never waits for one SKU. `QUANT_EVAL_ALLOWED_SKUS` in `constants.py` lists them:

| Label | torch device name | SMs | Runpod GPU type |
| --- | --- | --- | --- |
| H100 SXM | `NVIDIA H100 80GB HBM3` | 132 | `NVIDIA H100 80GB HBM3` |
| H100 PCIe | `NVIDIA H100 PCIe` | 114 | `NVIDIA H100 PCIe` |

| Rule | Detail |
| --- | --- |
| Dispatch | For an entry, the dispatcher requests `QUANT_EVAL_GPU_MODELS` and narrows Runpod offers to `QUANT_EVAL_RUNPOD_INSTANCE_TYPES`. |
| Check | Before loading a model, `evaluators/quant.check_gpu` requires the device name and SM count to match one entry. |
| Mismatch | `QuantGpuMismatch`: the container exits non-zero. This is an evaluation error, never a scored fail. |
| Record | Every result carries `eval_gpu` (`name`, `sm_count`, `sku`, `override`), stored in `task_nodes.eval_gpu`. |
| Override | `QUANT_EVAL_ALLOW_ANY_GPU=1` admits any GPU for testing. The result carries `override=true` and no `sku`. |

### Reference-only runs

A bare bf16 reference measurement may also run on an 80 GB A100. `QUANT_REFERENCE_EXTRA_SKUS` lists them:

| Label | torch device name | SMs |
| --- | --- | --- |
| A100 SXM | `NVIDIA A100-SXM4-80GB` | 108 |
| A100 PCIe | `NVIDIA A100 80GB PCIe` | 108 |

The dispatcher passes `reference_only=True`. It requests `QUANT_REFERENCE_GPU_MODELS`, narrows Runpod offers to `QUANT_REFERENCE_RUNPOD_INSTANCE_TYPES` and sets `QUANT_REFERENCE_ONLY=1`. The evaluator accepts the flag only when `MODELS` is exactly `QUANT_REFERENCE_MODEL` with no `QUANT_SPEC` and no `DECODED_MODEL_URLS`. Any other run with the flag exits non-zero (`QuantReferenceOnlyMisuse`), so an entry is never scored off the H100 family.

A reference-only run may score a second example set in the same deployment. `calibration_dataset` on the dispatcher sets `QUANT_CALIBRATION_DATASET_URL`, the url of the task's calibration rows:

| Rule | Detail |
| --- | --- |
| Scoring | The evaluator loads the model once and scores the test set, then the calibration rows, with the same engine. |
| Result | The calibration result is written under `QUANT_CALIBRATION_REFERENCE_RESULT_KEY` and returned as `EvaluationResultText.quant_calibration_reference`. |
| Independence | The test-set result is the same with or without the calibration rows. A calibration result that errored is dropped and the test-set result stands. |
| Misuse | `QUANT_CALIBRATION_DATASET_URL` without `QUANT_REFERENCE_ONLY=1` exits non-zero (`QuantReferenceOnlyMisuse`) before any model is loaded. |
| Unset | The run scores `DATASET_URL` only. |

A reference is stored under the SKU it ran on, and a score is only ever compared with the reference on the entry's SKU.

### Same-SKU bf16 reference

Scoring compares compression losses only as multiples of a bf16 reference scored on the same SKU. The scoring rule is in [Compression scoring](../scoring/README.md#compression-scoring). The reference is measured inside the evaluation deployments, so a submission and its reference share a GPU.

1. Per deployment, the dispatcher (`run_evaluation_basilica_quant`) sets `QUANT_REFERENCE_MODEL` and `QUANT_CACHED_REFERENCES`, a JSON map of `{reference_key: loss}` for the SKUs already cached.
2. After `check_gpu`, the evaluator scores the reference first when its SKU is not in the map. The reference uses the same test set and engine as the submission, with no spec. When the reference is itself one of the repos, it is scored once and its result is copied.
3. The result is written under `QUANT_REFERENCE_RESULT_KEY` and attached to the repo's result as `EvaluationResultText.quant_reference`.
4. A reference that errored or came back without a GPU record is logged and dropped. The submission's result stands, and finalise re-evaluates the row while its SKU has no reference.

<details>
<summary>Why the two H100 SKUs can differ in the low decimals</summary>

Kernel tiling, scheduling and reduction order read the GPU's SM count, and the two SKUs have different counts. The same weights can therefore score slightly differently on each, including a bf16 model. The scorer image targets no SM count. Normalising by a same-SKU reference removes the difference from rankings.

</details>

## See also

- [Compression scoring](../scoring/README.md#compression-scoring): how compression losses are normalised and ranked.
- [Evaluation](../../docs/miner_compression.md#evaluation): the miner-facing description.
- [Evaluation flow and debugging](../../ops/runbooks/evaluation_flow_debugging.md): the operator runbook.
- [Decoder sandbox](../../trainer/quant_decode/README.md): the decoder sandbox.
