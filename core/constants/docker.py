VALIDATOR_DOCKER_IMAGE = "gradientsio/text-evaluator:basilica"
VALIDATOR_DOCKER_IMAGE_DIFFUSION = "gradientsio/image-evaluator:basilica"
VALIDATOR_DOCKER_IMAGE_QUANT = "gradientsio/quant-evaluator:basilica"
VALIDATOR_DOCKER_IMAGE_DIFFUSION_TOOLKIT = "gradientsio/image-evaluator-toolkit:basilica"
# GRPO absolute scoring (validator/evaluation/evaluators/grpo_absolute.py): vLLM generation plus the reward libraries.
GRPO_EVALUATOR_DOCKER_IMAGE = "gradientsio/grpo-evaluator:basilica"
# Cascade tournament: the JSON job of the embedding scan (ops/tools/side_tournament/scan_embed.py), which runs on
# the GRPO evaluator image.
SIDE_EMBED_SCAN_JOB_ENV = "SIDE_EMBED_SCAN_JOB"

# Env vars used to signal KL-regularized instruct training to miner containers and evaluators.
USE_KL_ENV = "USE_KL"
KL_COEF_ENV = "KL_COEF"
# Set only for boss-round tasks: makes the instruct/DPO evaluators emit a per-example loss vector
# for the paired comparison. Off elsewhere so ordinary tasks do not pay the extra forward passes.
EMIT_PER_EXAMPLE_LOSSES_ENV = "EMIT_PER_EXAMPLE_LOSSES"

# Immutable lineage seed for every continuous-SFT lineage; eval pins tokenizer + chat template here,
# not original_model (the carried winner).
CONTINUOUS_SFT_TOKENIZER_REPO_ENV = "CONTINUOUS_SFT_TOKENIZER_REPO"

# Quant evaluator inputs. QUANT_SPEC is the JSON of the task's QuantFixedSpec and is absent for the
# freeform track; QUANT_FORMAT is the QuantFormat value and selects the expected kernel set.
QUANT_SPEC_ENV = "QUANT_SPEC"
# The JSON of the miner's QuantTarget (its bf16 reference loss, and for freeform the bar); set on every compression job.
QUANT_TARGET_ENV = "QUANT_TARGET"
# Path (in the cache volume mount) of the calibration-set JSON (core.models.quant_models.QuantCalibrationSet: the examples
# with the bf16 reference's per-example losses); set on every compression job.
QUANT_CALIBRATION_PATH_ENV = "QUANT_CALIBRATION_PATH"
QUANT_FORMAT_ENV = "QUANT_FORMAT"
# The bf16 reference every quant loss on the task is normalised by (the miner's own model on an own-model task,
# else the common input), and the JSON {reference_key: loss} of the SKUs whose reference is already cached. The
# evaluator scores the reference in the same deployment only when its own SKU is missing from the map.
QUANT_REFERENCE_MODEL_ENV = "QUANT_REFERENCE_MODEL"
QUANT_CACHED_REFERENCES_ENV = "QUANT_CACHED_REFERENCES"
# Set by the dispatcher for a bare bf16 reference measurement (the pre-pass): "1" lets the evaluator run on
# QUANT_REFERENCE_ALLOWED_SKUS (adds 80 GB A100s). The evaluator refuses it unless MODELS is exactly the reference
# model with no QUANT_SPEC and no DECODED_MODEL_URLS, so an entry can never be scored outside QUANT_EVAL_ALLOWED_SKUS.
QUANT_REFERENCE_ONLY_ENV = "QUANT_REFERENCE_ONLY"
# Optional, reference-only runs only: the url of the task's calibration rows (same tokenised JSONL as DATASET_URL). The
# evaluator scores the reference on them too, with the model it already loaded, and writes that result under
# QUANT_CALIBRATION_REFERENCE_RESULT_KEY. Set on any other run, the evaluator exits non-zero.
QUANT_CALIBRATION_DATASET_URL_ENV = "QUANT_CALIBRATION_DATASET_URL"
# Test boxes only, never set by the dispatcher: "1" lets the evaluator score on a GPU outside
# QUANT_EVAL_ALLOWED_SKUS (logged loudly, recorded as eval_gpu.override). Unset, any other GPU fails the container.
QUANT_EVAL_ALLOW_ANY_GPU_ENV = "QUANT_EVAL_ALLOW_ANY_GPU"
# Freeform track only: JSON {repo: {filename: presigned GET url}} for the decoded bf16 model the
# trainer uploaded; the evaluator scores those weights instead of the miner's HF artifact.
DECODED_MODEL_URLS_ENV = "DECODED_MODEL_URLS"
# GRPO absolute scoring inputs. GRPO_EVAL_SEED_KEY is the first part of every per-request sampling seed (the task id;
# the dispatcher sets it). GRPO_SCORE_BASE_MODEL=1 also scores ORIGINAL_MODEL, written under
# GRPO_BASE_REFERENCE_RESULT_KEY (validator/evaluation/constants.py) next to the repos' results.
GRPO_EVAL_SEED_KEY_ENV = "GRPO_EVAL_SEED_KEY"
GRPO_SCORE_BASE_MODEL_ENV = "GRPO_SCORE_BASE_MODEL"
# "1": a LoRA adapter submission is the miner's failed evaluation, never merged. Set by the dispatcher for Cascade
# side tournament round tasks (OWN_PREVIOUS_ROUND), where each miner trains from its own previous output, so the task's
# original model is not the base an adapter was trained on.
GRPO_REQUIRE_FULL_WEIGHTS_ENV = "GRPO_REQUIRE_FULL_WEIGHTS"
# "1": generate only, grade nothing. Set by the dispatcher for a task graded by the code tests reward: each repo's entry is
# its sampled answers (validator/evaluation/code_grading.py), graded afterwards by the code grader outside the pod.
GRPO_GENERATE_ONLY_ENV = "GRPO_GENERATE_ONLY"
# "1": no generation time limit (GRPO_EVAL_GENERATION_TIMEOUT_SECONDS) and no kill of a long generation: every sample runs
# to its end (the token cap, a benchmark rule, still applies). Set by the dispatcher for the Cascade side tournament's
# sharded evals (run_evaluation_basilica_grpo_absolute, time_limit=False), which are never stopped on a wall-clock limit.
GRPO_EVAL_NO_TIME_LIMIT_ENV = "GRPO_EVAL_NO_TIME_LIMIT"
# JSON object of generation settings over the evaluator's own (generation_settings): only samples_per_prompt,
# temperature, top_p, top_k and max_new_tokens. Set by the dispatcher for the Cascade crown runner's Runpod slice re-run
# (validator/side_tournament/lium.py runpod_slice_scores), so it decodes as the crown box did.
GRPO_EVAL_DECODING_ENV = "GRPO_EVAL_DECODING"
# Written last by the decode job, so its presence marks a complete upload.
DECODED_MODEL_INDEX_NAME = "index.json"

# An entrant's training Dockerfiles, first match wins. The validator's image builds (validator/tournament/image_builds.py)
# pick from these tuples and the registration lint (validator/tournament/registration_lint.py) checks the text one.
DEFAULT_TEXT_DOCKERFILE_PATH = "ops/docker/standalone-text-trainer.dockerfile"
LEGACY_TEXT_DOCKERFILE_PATH = "dockerfiles/standalone-text-trainer.dockerfile"
TEXT_DOCKERFILE_PATHS = (DEFAULT_TEXT_DOCKERFILE_PATH, LEGACY_TEXT_DOCKERFILE_PATH)

DEFAULT_IMAGE_DOCKERFILE_PATH = "ops/docker/standalone-image-trainer.dockerfile"
LEGACY_IMAGE_DOCKERFILE_PATH = "dockerfiles/standalone-image-trainer.dockerfile"
IMAGE_DOCKERFILE_PATHS = (DEFAULT_IMAGE_DOCKERFILE_PATH, LEGACY_IMAGE_DOCKERFILE_PATH)

DEFAULT_IMAGE_TOOLKIT_DOCKERFILE_PATH = "ops/docker/standalone-image-toolkit-trainer.dockerfile"
LEGACY_IMAGE_TOOLKIT_DOCKERFILE_PATH = "dockerfiles/standalone-image-toolkit-trainer.dockerfile"
IMAGE_TOOLKIT_DOCKERFILE_PATHS = (DEFAULT_IMAGE_TOOLKIT_DOCKERFILE_PATH, LEGACY_IMAGE_TOOLKIT_DOCKERFILE_PATH)
