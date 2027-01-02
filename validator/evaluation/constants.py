from core.constants.datasets import GRPO_DEFAULT_FIELD_PROMPT
from core.models.quant_models import QuantActivationFormat
from core.models.quant_models import QuantEvalSku
from core.models.quant_models import QuantFormat


DIFFUSION_TEXT_GUIDED_EVAL_WEIGHT = 0.5


DOCKER_EVAL_HF_CACHE_DIR = "/root/.cache/huggingface"

# DPO evaluation
TRL_DPO_FIELD_PROMPT = "prompt"
TRL_DPO_FIELD_CHOSEN = "chosen"
TRL_DPO_FIELD_REJECTED = "rejected"

# GRPO evaluation
TRL_GRPO_FIELD_PROMPT = GRPO_DEFAULT_FIELD_PROMPT

# Default, fixed Hyperparameters
BETA_DPO = 0.1
BETA_GRPO = 0.5

# GRPO evaluation
GRPO_INITIAL_BATCH_SIZE = 16
GRPO_KL_BATCH_SIZE = 1
# Per-example loss extraction must run one example per forward. The reported eval_loss is produced
# at eval batch size 1, so this is what makes mean(per_example_losses) == eval_loss exact rather
# than an approximation, and it avoids any dependence on padding being neutral across a batch.
# Do not raise this.
PER_EXAMPLE_LOSS_BATCH_SIZE = 1
# Sequence-position chunk size for the per-example CE pass. Keeps the transient fp32
# logits×vocab footprint bounded on long 70B examples instead of materialising the full
# shifted logits tensor in float32 at once.
PER_EXAMPLE_LOSS_CE_CHUNK_SIZE = 512
GRPO_DEFAULT_NUM_GENERATIONS = 2
GRPO_KL_SEQUENCE_LENGTH = 512

# GRPO absolute scoring (evaluators/grpo_absolute.py): each model is scored on its own through vLLM, four samples per
# prompt, with no cross-repo normalisation and no KL step. The sampling settings are Affine's grading settings except
# the token cap, which covers thinking and answer together.
GRPO_EVAL_SAMPLES_PER_PROMPT = 4
GRPO_EVAL_TEMPERATURE = 1.0
GRPO_EVAL_TOP_P = 0.95
GRPO_EVAL_TOP_K = 20
GRPO_EVAL_MAX_NEW_TOKENS = 32768
GRPO_EVAL_ENABLE_THINKING = True
# Kept in the completion text so the reasoning split sees </think> even when a tokenizer marks it special.
GRPO_EVAL_SKIP_SPECIAL_TOKENS = False
# Per-request seed: int(sha256(f"{seed_key}:{row_index}:{sample_index}").hexdigest()[:12], 16). The rule's text is part
# of the eval-set fingerprint, so changing the rule changes the fingerprint.
GRPO_EVAL_SEED_RULE = "int(sha256(f'{seed_key}:{row_index}:{sample_index}').hexdigest()[:12], 16)"
GRPO_EVAL_SEED_HEX_CHARS = 12
# The loop rule, part of the scoring rules and of the eval-set fingerprint (GrpoGenerationSettings.loop_stop): a sample
# is stopped, and scores 0, as soon as the same GRPO_EVAL_LOOP_NGRAM_TOKENS-token sequence has appeared
# GRPO_EVAL_LOOP_REPEATS times in its output (grpo_loops). The same rule for every model: a sample that repeats itself
# verbatim is penalised even if it might have recovered. Calibrated on 9,000 samples of MiMo-V2.6-Distill-Qwen-9B on the
# math task (1,000 at a 32k cap, 8,000 at 8k): it fires on 8 of the 10 32k samples whose capped tail repeats itself,
# on 2.2% of all 32k samples and 0.2% of the 8k ones, and on 6 of 1,473 correct samples (formula-heavy answers that
# restate the same expression). Shorter sequences or fewer repeats stop much ordinary long reasoning (16 tokens x 4
# repeats would stop 44% of correct 32k samples). Most capped samples are not verbatim loops, so it saves little time.
GRPO_EVAL_LOOP_NGRAM_TOKENS = 48
GRPO_EVAL_LOOP_REPEATS = 10
# Reasoning tags. Reward functions grade the text after the LAST close tag, or the whole completion when it has none
# (grpo_generation.answer_text), the content service's rule for the training rollouts.
GRPO_REASONING_OPEN_TAG = "<think>"
GRPO_REASONING_CLOSE_TAG = "</think>"
# Rows graded per worker task. Small, so the 500 test rows spread evenly over the workers and one slow expression holds
# up only its own few rows; large enough that a task is not dominated by sending it to a worker. Reward functions run in
# the main thread of worker processes (math-verify's timeouts use signals, which only work there), never in threads.
GRPO_EVAL_GRADING_CHUNK_ROWS = 8
# Most grading worker processes, further bounded by the CPUs this process may run on and by the number of chunks. Each
# worker imports the reward functions' libraries (sympy and math-verify, a few hundred MB each). The math reward takes
# about 0.5 ms per sample on simple answers (measured on one core), so 4,000 samples are seconds of work and only slow
# expressions, each bounded by math-verify's own timeout, need parallelism; 8 workers cover that without a process per
# core on a large host. Basilica eval containers get EVAL_BASILICA_CPU (4) CPUs by quota, which CPU affinity does not
# show, so the cap also keeps oversubscription there at 2x.
GRPO_EVAL_MAX_GRADING_PROCESSES = 8
# Wall-clock bound on grading one repo's samples (grpo_rewards.grade_in_workers): a worker stuck in a reward function
# would otherwise hold the pod until the backend kills it. Grading 2,000 samples takes seconds (see above); the bound
# allows for many slow expressions, each capped by math-verify's own timeouts, and fits inside
# GRPO_EVAL_GENERATION_TIMEOUT_MARGIN_SECONDS with the pod start and download. Past it the repo gets an evaluation error.
GRPO_EVAL_GRADING_TIMEOUT_SECONDS = 600
# Under the code tests reward (validator/tasks/rewards/code_tests.py) each sample runs up to one program per test,
# 6 s each, stopping at the first failure, and at most 12 s in all (its per-sample budget; a breach scores 0). The plan's
# bound, 500 rows x 4 samples x 10 tests x 6 s = 120,000 program-seconds, cannot fit 600 s on any pod (200 programs at
# once), so the budget caps it: 2,000 samples x 12 s = 24,000 program-seconds at worst. The evaluator runs about one
# program per CPU (GRPO_EVAL_MAX_GRADING_PROCESSES workers, each running SIDE_CODE_PARALLEL = CPUs // workers programs at
# once), so the worst case fits 600 s only with 40 or more CPUs (48 with 20% headroom): 24,000 / 32 = 750 s on 32 CPUs,
# 6,000 s on Basilica's 4. A miner's model that writes slow programs then gets an evaluation error, not a zero. Honest
# answers are far from it: a trivial program costs about 70 ms in its namespaces (measured on a 2026 8-CPU box), so
# 2,000 samples x 10 tests is about 1,400 program-seconds plus the programs' own work, 175 s on 8 CPUs.
# Code tasks are not graded on the pod (it cannot cut the programs' network): the code grader grades them in a
# `--network none` container on a CPU host (validator/evaluation/code_grader.py), with a time bound that scales with its
# CPUs: the worst case (every sample at its 12 s budget) x CODE_GRADING_HEADROOM / CPUs, never under
# GRPO_EVAL_GRADING_TIMEOUT_SECONDS.
CODE_GRADING_HEADROOM = 1.25
# Added to the grading bound for the whole container run: start, image pull when the host lacks it, the self-test.
CODE_GRADING_START_SLACK_SECONDS = 1800
# The code grader host (docs/developer.md). SIDE_CODE_GRADER_BACKEND=docker enables it; unset, a code task is an
# evaluation error before any pod starts. SIDE_CODE_GRADER_DOCKER_HOST is the docker daemon to run on (DOCKER_HOST syntax,
# e.g. ssh://grader@10.0.0.5; unset: the local daemon), SIDE_CODE_GRADER_CPUS the CPUs each grading container gets,
# SIDE_CODE_GRADER_IMAGE its image (default: the GRPO evaluator image), SIDE_CODE_GRADER_MEMORY its memory limit (docker
# syntax; default from its CPUs, see CODE_GRADER_MEMORY_BASE_GB) and SIDE_CODE_GRADER_CONCURRENCY how many containers
# this validator runs there at once (default stages.FINAL_FIELD: the final's code files are graded side by side).
CODE_GRADER_BACKEND_ENV = "SIDE_CODE_GRADER_BACKEND"
CODE_GRADER_DOCKER_HOST_ENV = "SIDE_CODE_GRADER_DOCKER_HOST"
CODE_GRADER_CPUS_ENV = "SIDE_CODE_GRADER_CPUS"
CODE_GRADER_IMAGE_ENV = "SIDE_CODE_GRADER_IMAGE"
CODE_GRADER_MEMORY_ENV = "SIDE_CODE_GRADER_MEMORY"
CODE_GRADER_CONCURRENCY_ENV = "SIDE_CODE_GRADER_CONCURRENCY"
CODE_GRADER_DOCKER_BACKEND = "docker"
# Most processes in one grading container (docker --pids-limit): the workers, their programs and the programs' children.
CODE_GRADER_PIDS_LIMIT = 8192
# The grading container's other bounds, so no program can fill the grader host: a read-only root filesystem; /tmp, where
# the programs' work dirs are, a tmpfs of CODE_GRADER_TMPFS_SIZE that programs cannot write outside their own dirs
# (mode 755, the preflight closes /dev/shm too); open files per process; System V IPC off (no segment, queue or semaphore
# set can be made, so none can carry data between programs; POSIX queues are off through the programs' rlimit); and a
# memory limit that is always set: SIDE_CODE_GRADER_MEMORY, or CODE_GRADER_MEMORY_BASE_GB + CODE_GRADER_MEMORY_PER_CPU_GB
# per CPU (the grader and its workers, the tmpfs, about one program of up to 1 GB per CPU). Programs' OOM score is 1000,
# so at the limit the kernel kills a program, not the grader. CODE_GRADER_TMPFS_INODES caps the files and directories on
# the tmpfs well below what a work dir's removal (code_tests' cleanup_s, 5 s) deletes: a 260,000-directory chain took
# 6.1 s to remove on tmpfs, so 32,768 take under 1 s. Honest programs need a handful; the lock files take one per row
# of a job (at most 1,024 answers rows). A sample that finds /tmp full scores 0 (the job's own programs filled it),
# and the trash is emptied before every sample (code_tests).
CODE_GRADER_TMPFS_SIZE = "1g"
CODE_GRADER_TMPFS_INODES = 32768
CODE_GRADER_TMPFS = f"/tmp:rw,nosuid,nodev,noexec,size={CODE_GRADER_TMPFS_SIZE},nr_inodes={CODE_GRADER_TMPFS_INODES},mode=755"
CODE_GRADER_NOFILE = 4096
CODE_GRADER_SYSCTLS = ("kernel.shmmni=0", "kernel.msgmni=0", "kernel.sem=250 32000 32 0")
CODE_GRADER_MEMORY_BASE_GB = 8
CODE_GRADER_MEMORY_PER_CPU_GB = 1
# Wall-clock time limit of one repo's generation (model download, LoRA merge, vLLM load, 500 prompts x 4 samples of up
# to GRPO_EVAL_MAX_NEW_TOKENS tokens), counted from the start of its generation subprocess. The time is the model's: at
# the limit every engine aborts its unfinished samples, which score 0 like a sample that hits the token cap, and the
# model is scored on the rest. Only an engine that finished no sample at all by then is an evaluation error. Measured
# on 2x H100 PCIe with these settings (500 prompts x 4 at the 32k cap, data parallel): the untrained base model takes
# 9,610 s (48% of its samples capped), a trained one 3,620 s; the base model is the slow case, since capped samples run
# the full 32k tokens; a model whose samples mostly reach the cap would need about 15,800 s. 3.5 h, plus
# GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS, leaves GRPO_EVAL_GENERATION_TIMEOUT_MARGIN_SECONDS of the 4 h backend limits
# (EVAL_RUNPOD_MAX_DURATION_SECONDS and EVAL_BASILICA_TIMEOUT).
GRPO_EVAL_GENERATION_TIMEOUT_SECONDS = 12600
# A generation process still running this long after the time limit (its engines should have stopped at the limit and
# written their samples) is hung: its process tree is killed and the repo gets an evaluation error, so a hung vLLM engine
# cannot hold the pod until the backend kills it and lose the result.
GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS = 300
# On a generation kill the generation process gets SIGTERM and this long to stop its engine processes (each in its own
# process group, which a SIGKILL of the generation process's group does not reach) before it is killed.
GRPO_EVAL_STOP_GRACE_SECONDS = 30
# Left of the tighter backend limit after GRPO_EVAL_GENERATION_TIMEOUT_SECONDS and GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS
# (checked by a test): pod start, the dataset download and self-test before, grading and writing the result after.
GRPO_EVAL_GENERATION_TIMEOUT_MARGIN_SECONDS = 1500
# Rows handed to each reward function when the self-test validates it, before any model is loaded.
GRPO_EVAL_SELF_TEST_ROWS = 10
# Share of the self-test rows whose own gold answer, boxed, may fail to grade 1.0 before the evaluation stops. A broken
# gold column fails every row; Affine's question bank has a few answers math-verify cannot read back (about 0.7% of
# rollouts disagree with Affine's own reward), and one of those among the first rows must not hold every evaluation.
GRPO_EVAL_GOLD_SELF_TEST_MAX_FAILING_SHARE = 0.5
# GPUs per GRPO absolute-scoring evaluation, used data parallel: one full engine per GPU (a 9B model fits one H100 with
# room for the KV cache), the prompts split between them. Generation is decode-bound and the requests are independent,
# so two engines halve the wall time where tensor parallel would buy far less. Two are what keeps the base model's
# 9,610 s (GRPO_EVAL_GENERATION_TIMEOUT_SECONDS) inside the limit. The engines' max_num_seqs is left at vLLM's
# default: 256 and 512 measured no faster, because the KV cache, not the sequence limit, bounds the batch.
GRPO_EVAL_GPU_COUNT = 2
# How often the generation subprocess checks its engine processes; the first to fail stops the others.
GRPO_EVAL_SHARD_POLL_SECONDS = 5
# Results-file key the base model's result is written under when GRPO_SCORE_BASE_MODEL=1, next to the repos' results.
GRPO_BASE_REFERENCE_RESULT_KEY = "grpo_base_reference"
# Task-type string the absolute GRPO evaluation reports to the remote backends. It differs from "grpo" so Runpod's
# SEQUENTIAL_EVAL_TASK_TYPES (the within-batch evaluator's one-pod-at-a-time rule) does not apply.
GRPO_ABSOLUTE_EVAL_TASK_TYPE = "grpo_absolute"
# Task-type string of the side tournament's embedding scan pod (one GPU, the GRPO evaluator image).
SIDE_EMBED_SCAN_TASK_TYPE = "side_embed_scan"
SIDE_EMBED_SCAN_GPU_COUNT = 1
# Set in-process before vLLM is imported. FlashInfer's top-k/top-p sampler JIT-compiles with nvcc, which the image lacks.
GRPO_VLLM_ENV = {
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}
GRPO_VLLM_TOKENIZER_MODE = "hf"
GRPO_VLLM_CONFIG_FORMAT = "hf"
GRPO_VLLM_LOAD_FORMAT = "safetensors"
# No sampling defaults or stop tokens from a submission's generation_config.json; stop tokens come from the original
# model (grpo_vllm.original_stop_token_ids).
GRPO_VLLM_GENERATION_CONFIG = "vllm"
# The evaluation is text only: a multimodal checkpoint is served without its vision tower, so it needs no processor
# files. vLLM ignores the flag for a text-only model.
GRPO_VLLM_LANGUAGE_MODEL_ONLY = True
# Off: the prompts are short and samples share only their prompt, so there is little to reuse, and on the hybrid
# (linear-attention) Qwen3.5 architecture vLLM's prefix caching runs in "align" mode, which cost throughput and KV
# space. Measured on MiMo-V2.6-Distill-Qwen-9B, 1x H100, 600 requests at a 4k cap: 5,685 vs 4,933 tokens/s and 1.17 M
# vs 0.94 M tokens of KV cache. Caching changes no sampling rule, so it is not part of the eval-set fingerprint.
GRPO_VLLM_ENABLE_PREFIX_CACHING = False
# How often each engine logs its progress (requests finished, tokens/s): vLLM's own progress bar and stats are off.
GRPO_VLLM_PROGRESS_LOG_SECONDS = 300
# When set (the Cascade crown runner sets it on its node), each engine also writes its progress there at every progress
# log, as "<samples finished> <samples> <tokens>" in one file per device, which the validator reads as the run's progress
# counter (a stall alert, never a stop).
GRPO_VLLM_PROGRESS_DIR_ENV = "GRPO_PROGRESS_DIR"
# How often an evaluation loop without its own interval (evaluation_config.log_interval_seconds) logs its progress.
EVAL_PROGRESS_LOG_SECONDS = 60
# The engine's global seed. Every request carries its own seed (grpo_generation), so this only fixes whatever vLLM
# samples without one; pinned so a re-run of an evaluation draws the same samples.
GRPO_VLLM_SEED = 0

BASILICA_GPU_MODELS = ["A100"]
BASILICA_SGLANG_MIN_GPU_MEMORY_GB = 80

# Quant evaluation (vLLM prompt-logprob scorer). vLLM picks the kernel per GPU class (Machete and
# CutlassW4A8 on H100, Marlin on A100), so quant evals run on the H100 family only: SXM and PCIe are
# both allowed, and neither is preferred, so a task never waits for one SKU. Each submission is scored
# in its own deployment. Within the family, Humming's W3 tiling and Machete's stream-K decomposition
# read the SM count, so the two SKUs can differ in the low decimals; every result records its SKU
# (eval_gpu). The evaluator reads its GPU before loading any model and refuses (an evaluation error,
# never a scored fail) one whose device name and SM count match no entry here, unless
# QUANT_EVAL_ALLOW_ANY_GPU is set (test boxes only; logged loudly and recorded as override).
QUANT_EVAL_GPU_MODELS = ["H100"]
QUANT_EVAL_ALLOWED_SKUS = (
    QuantEvalSku(label="H100 SXM", device_name="NVIDIA H100 80GB HBM3", sm_count=132, runpod_gpu_type="NVIDIA H100 80GB HBM3"),
    QuantEvalSku(label="H100 PCIe", device_name="NVIDIA H100 PCIe", sm_count=114, runpod_gpu_type="NVIDIA H100 PCIe"),
)
# dstack's "H100" names the GPU class, not a SKU (H100 NVL is not listed above), so Runpod offers are
# narrowed by instance type (the Runpod GPU type id) to the allowed SKUs.
QUANT_EVAL_RUNPOD_INSTANCE_TYPES = [sku.runpod_gpu_type for sku in QUANT_EVAL_ALLOWED_SKUS]
# A bf16 reference measured on its own (the pre-pass: own-model, task-common and calibration references) may also
# run on an 80 GB A100. Only quant kernels differ by GPU class; a bf16 model scores within the low decimals anywhere.
# Such a reference is stored under its own SKU label, and every score is normalised by the reference on the SKU its
# entry was scored on (reference_on), so an A100 row is never a denominator for an H100 entry: it only sets the
# target published to the miner, and the scoring deployment measures its own SKU's reference in place.
# Entries themselves stay on QUANT_EVAL_ALLOWED_SKUS.
QUANT_REFERENCE_EXTRA_SKUS = (
    QuantEvalSku(label="A100 SXM", device_name="NVIDIA A100-SXM4-80GB", sm_count=108, runpod_gpu_type="NVIDIA A100-SXM4-80GB"),
    QuantEvalSku(label="A100 PCIe", device_name="NVIDIA A100 80GB PCIe", sm_count=108, runpod_gpu_type="NVIDIA A100 80GB PCIe"),
)
QUANT_REFERENCE_ALLOWED_SKUS = QUANT_EVAL_ALLOWED_SKUS + QUANT_REFERENCE_EXTRA_SKUS
QUANT_REFERENCE_GPU_MODELS = ["H100", "A100"]
QUANT_REFERENCE_RUNPOD_INSTANCE_TYPES = [sku.runpod_gpu_type for sku in QUANT_REFERENCE_ALLOWED_SKUS]
# GRPO absolute-scoring evals run on the quant evals' H100 family (SXM or PCIe, neither preferred): the wall-time
# budget (GRPO_EVAL_GENERATION_TIMEOUT_SECONDS) is sized on H100 throughput, and a slower GPU would run past it.
GRPO_EVAL_GPU_MODELS = QUANT_EVAL_GPU_MODELS
GRPO_EVAL_RUNPOD_INSTANCE_TYPES = QUANT_EVAL_RUNPOD_INSTANCE_TYPES
QUANT_VLLM_MAX_NUM_SEQS = 1
QUANT_VLLM_LOGPROBS_MODE = "raw_logprobs"
QUANT_VLLM_SEED = 0
# What the quant engine reads besides the repo's weights and config.json (see quant_vllm): the HF tokenizer, as
# quant prep used; HF-format config only, never params.json; safetensors only, so consolidated*.safetensors cannot
# switch the loader to Mistral format; and no sampling defaults from the repo's generation_config.json.
QUANT_VLLM_TOKENIZER_MODE = "hf"
QUANT_VLLM_CONFIG_FORMAT = "hf"
QUANT_VLLM_LOAD_FORMAT = "safetensors"
QUANT_VLLM_GENERATION_CONFIG = "vllm"
# Set in-process before vLLM is imported. The engine stays in this process (so apply_model needs no
# pickling), and FlashInfer's top-k/top-p sampler is off: it JIT-compiles with nvcc, which the image lacks.
QUANT_VLLM_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}
# Results-file key the quant evaluator writes the same-deployment bf16 reference under, next to the repo's result.
QUANT_REFERENCE_RESULT_KEY = "quant_reference"
# Results-file key a reference-only run writes the reference's result on the calibration rows under, when it was given them.
QUANT_CALIBRATION_REFERENCE_RESULT_KEY = "quant_calibration_reference"
# Reported quant_failure reasons are cut to this length.
QUANT_FAILURE_REASON_MAX_CHARS = 350
# A repo's config.json over this size is not parsed (an honest one is a few KB; a huge one is a memory and disk
# attack on the shared eval container, so it is a scored fail before json.loads sees it).
QUANT_CONFIG_MAX_BYTES = 1 << 20
# vLLM 0.31.0 kernel classes each fixed-track format must load through on H100.
QUANT_EXPECTED_KERNEL_CLASSES: dict[QuantFormat, frozenset[str]] = {
    QuantFormat.W4A16_SYM_G128: frozenset({"MacheteLinearKernel"}),
    QuantFormat.W4A8_FP8_G128: frozenset({"CutlassW4A8LinearKernel"}),
    QuantFormat.W3A16_ASYM_G128: frozenset({"HummingLinearKernel"}),
    QuantFormat.W3A16_SYM_G128: frozenset({"HummingLinearKernel"}),
    QuantFormat.W2A16_ASYM_G128: frozenset({"HummingLinearKernel"}),
    QuantFormat.W2A16_ASYM_G64: frozenset({"HummingLinearKernel"}),
    QuantFormat.W2A16_SYM_G64: frozenset({"HummingLinearKernel"}),
    QuantFormat.W2A16_ASYM_G32: frozenset({"HummingLinearKernel"}),
}
# Mixed precision: the kernels a layer of each weight bit-width may run (int weights, bf16 activations, any group size
# and symmetry). Measured on H100 with vLLM 0.31.0 for all 18 layer formats: 2- and 3-bit run Humming; 4-bit runs
# Machete at g64/g128 (sym and asym) and Marlin at g32.
QUANT_MIXED_EXPECTED_KERNEL_CLASSES: dict[int, frozenset[str]] = {
    2: frozenset({"HummingLinearKernel"}),
    3: frozenset({"HummingLinearKernel"}),
    4: frozenset({"MacheteLinearKernel", "MarlinLinearKernel"}),
}
# vLLM's fused Linear layers and the checkpoint layers each one loads.
QUANT_FUSED_LINEAR_SHARDS: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}
# vLLM 0.31.0 compressed-tensors scheme classes and the activation format each one runs. The kernel
# class alone does not pin it: a W4A8-int8 checkpoint routes to Machete like W4A16.
QUANT_SCHEME_ACTIVATIONS: dict[str, QuantActivationFormat] = {
    "CompressedTensorsWNA16": QuantActivationFormat.BF16,
    "CompressedTensorsW4A8Fp8": QuantActivationFormat.FP8,
    "CompressedTensorsWNA8Int": QuantActivationFormat.INT8,
}

EVAL_BASILICA_CPU = "4"
EVAL_BASILICA_MEMORY = "64Gi"
EVAL_BASILICA_TTL_SECONDS = 28800
EVAL_BASILICA_TIMEOUT = 14400
EVAL_BASILICA_DEPLOYMENT_NAME_PREFIX = "god-eval-"
EVAL_BASILICA_CREATE_SPACING_SECONDS = 5
EVAL_BASILICA_MAX_RETRIES = 3
EVAL_BASILICA_RETRY_DELAY_SECONDS = 30
EVAL_BASILICA_POLL_INTERVAL_SECONDS = 300
EVAL_BASILICA_MAX_POLL_SECONDS = 28800
EVAL_BASILICA_MAX_CONSECUTIVE_POLL_FAILURES = 5
EVAL_BASILICA_FAILED_POLL_RECHECK_SECONDS = 30
EVAL_DEPLOYMENT_READY_TIMEOUT_SECONDS = 1800
EVAL_RESUME_HEALTH_GRACE_SECONDS = 60
EVAL_DB_MAX_CONCURRENT_WRITES = 2
EVAL_DB_RETRY_ATTEMPTS = 4
EVAL_DB_RETRY_BASE_DELAY_SECONDS = 1.0

# HuggingFace container env vars (shared across all eval containers)
_HF_CONTAINER_ENV_BASE = {
    "HF_HOME": "/root/.cache/huggingface",
    "TRANSFORMERS_CACHE": "/root/.cache/huggingface/hub",
    "HF_DATASETS_CACHE": "/root/.cache/huggingface/datasets",
    "HUGGINGFACE_HUB_CACHE": "/root/.cache/huggingface/hub",
    # Avoid CUDA allocator fragmentation OOMs on long-sequence 70B multi-GPU evals when
    # materialising per-example logits (boss-round paired loss vectors).
    # PyTorch 2.9+ prefers PYTORCH_ALLOC_CONF; keep the legacy name for older images.
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
}


def _hf_auth_env_from_host() -> dict[str, str]:
    """Pass HF_READ_ONLY_TOKEN into Basilica/eval containers.

    huggingface_hub authenticates via HF_TOKEN (or HUGGING_FACE_HUB_TOKEN). Our
    evaluators also read HUGGINGFACE_TOKEN. Only the read-only token is used.
    """
    import os

    token = (os.environ.get("HF_READ_ONLY_TOKEN") or "").strip()
    if not token:
        return {}
    return {
        "HF_TOKEN": token,
        "HUGGING_FACE_HUB_TOKEN": token,
        "HUGGINGFACE_TOKEN": token,
    }


def hf_container_env(*, enable_hf_transfer: bool = True) -> dict[str, str]:
    return {
        **_HF_CONTAINER_ENV_BASE,
        "HF_HUB_ENABLE_HF_TRANSFER": "1" if enable_hf_transfer else "0",
        **_hf_auth_env_from_host(),
    }


def __getattr__(name: str):
    # Resolve at access time so .vali.env tokens loaded after import are picked up.
    if name == "HF_CONTAINER_ENV":
        return hf_container_env(enable_hf_transfer=True)
    if name == "HF_CONTAINER_ENV_IMAGE":
        return hf_container_env(enable_hf_transfer=False)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Eval-deployment reconciler: a live Basilica deployment with no backing eval row, or an
# active eval row whose deployment is gone, must be older/staler than this grace window
# before the reconciler acts on it. Protects the brief reserve -> deploy -> persist window
# (and any list() staleness) so an in-flight eval is never reaped mid-startup.
EVAL_ORPHAN_GRACE_SECONDS = 7200

# Grace for RELEASING a ghost reservation whose deployment is provably absent from a fresh Basilica
# list(). This is the opposite direction from orphan reaping: a reservation only becomes a ghost
# once its deployment_id was stamped post-readiness (Basilica already knew it), so a still-booting
# deployment (deployment_id NULL) can never be false-positived here — it is covered by the long
# orphan grace instead. So this can be short: release a dead deployment's GPUs in ~2 reconcile
# cycles rather than making the cap wait the full 30 min.
EVAL_GHOST_GRACE_SECONDS = 240

EVAL_RUNPOD_ORPHAN_GRACE_SECONDS = 2100
# Runpod's hard limit on one eval pod's life (its max_duration): a pod whose evaluator hangs is stopped and billed no
# further. 4 h covers the longest evaluation, a GRPO absolute one (GRPO_EVAL_GENERATION_TIMEOUT_SECONDS, its kill grace and its
# margin, checked by a test).
EVAL_RUNPOD_MAX_DURATION_SECONDS = 14400
