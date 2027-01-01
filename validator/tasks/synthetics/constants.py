import os

from validator.tasks.datasets.constants import GRPO_ROLLOUT_TEST_SAMPLE_ROWS


PERCENTAGE_OF_TASKS_THAT_SHOULD_BE_INSTRUCT_TEXT = 0.75
PERCENTAGE_OF_INSTRUCT_TASKS_THAT_SHOULD_BE_CHAT = 0.5
PERCENTAGE_OF_TASKS_THAT_SHOULD_BE_IMAGE = 0.15
PERCENTAGE_OF_TASKS_THAT_SHOULD_BE_DPO = 0.20
# GRPO is the remainder of the text split (image is selected independently).
PERCENTAGE_OF_TASKS_THAT_SHOULD_BE_GRPO = (
    1
    - PERCENTAGE_OF_TASKS_THAT_SHOULD_BE_INSTRUCT_TEXT
    - PERCENTAGE_OF_TASKS_THAT_SHOULD_BE_DPO
)

INSTRUCT_KL_TASK_PROBABILITY = 0.2
INSTRUCT_KL_COEFFICIENT_MIN = 0.1
INSTRUCT_KL_COEFFICIENT_MAX = 1.5

TEXT_SYNTH_MODEL = "Qwen/Qwen3-32B"
TEXT_SYNTH_MODEL_TEMPERATURE = 0.6
TEXT_SYNTH_MODEL_MAX_TOKENS = 5024
END_OF_REASONING_TAG = "</think>"

IMAGE_PROMPT_GEN_MODEL = "Qwen/Qwen3-32B"
IMAGE_PROMPT_GEN_MODEL_TEMPERATURE = 0.4
IMAGE_PROMPT_GEN_MODEL_MAX_TOKENS = 5024
PERSON_GEN_RETRIES = 3
IMAGE_SYNTH_FACE_IMAGE_URL = "https://thispersondoesnotexist.com/random-person.jpeg"
PERSON_SYNTH_DS_PREFIX = "person"
IMAGE_SYNTH_CATEGORY_STYLE = "style"
IMAGE_SYNTH_CATEGORY_PERSON = "person"
IMAGE_SYNTH_CATEGORY_LOGO = "logo"
IMAGE_SYNTH_CATEGORY_SOCIAL = "social"
IMAGE_SYNTH_CATEGORY_DESIGN = "design"
IMAGE_SYNTH_CATEGORY_PRODUCT = "product"
IMAGE_SYNTH_CATEGORY_COMPOSE = "compose"  # an invented mascot and an invented style, combined only in the test split
IMAGE_SYNTH_CATEGORY_WEIGHTS = {
    IMAGE_SYNTH_CATEGORY_STYLE: 0.12,
    IMAGE_SYNTH_CATEGORY_PERSON: 0.10,
    IMAGE_SYNTH_CATEGORY_LOGO: 0.15,
    IMAGE_SYNTH_CATEGORY_SOCIAL: 0.13,
    IMAGE_SYNTH_CATEGORY_DESIGN: 0.10,
    IMAGE_SYNTH_CATEGORY_PRODUCT: 0.20,
    IMAGE_SYNTH_CATEGORY_COMPOSE: 0.20,
}
IMAGE_EDIT_TASK_PROBABILITY = float(os.getenv("IMAGE_EDIT_TASK_PROBABILITY", "0.4"))
IMAGE_SYNTH_RECENT_CONCEPT_LIMIT = int(os.getenv("IMAGE_SYNTH_RECENT_CONCEPT_LIMIT", "24"))
IMAGE_SYNTH_CONCEPT_SIMILARITY_LIMIT = float(
    os.getenv("IMAGE_SYNTH_CONCEPT_SIMILARITY_LIMIT", "0.55")
)
LOGO_SYNTH_DS_PREFIX = "logo"
SOCIAL_SYNTH_DS_PREFIX = "social"
DESIGN_SYNTH_DS_PREFIX = "design"
PRODUCT_SYNTH_DS_PREFIX = "product"
EDIT_SYNTH_DS_PREFIX = "edit"

IMAGE_GEN_MODEL = "FLUX.1-schnell"
IMAGE_GEN_STEPS = 8
IMAGE_GEN_CFG_SCALE = 3

MIN_IMAGE_SYNTH_PAIRS = 10
MAX_IMAGE_SYNTH_PAIRS = 50
# Held-out pairs generated on top of the training pairs, so a bigger test split never shrinks the training set.
IMAGE_SYNTH_TEST_PAIRS = 8

MIN_IMAGE_WIDTH = 1024
MAX_IMAGE_WIDTH = 1024
MIN_IMAGE_HEIGHT = 1024
MAX_IMAGE_HEIGHT = 1024
IMAGE_RESOLUTION_STEP = 64

MIN_IMAGE_COMPETITION_HOURS = 0.5
MAX_IMAGE_COMPETITION_HOURS = 1.0
# Applied to Qwen-Image / Qwen-Image-Edit and to MOSS-Image-Base edit tasks.
QWEN_IMAGE_EXTRA_COMPETITION_HOURS = 0.5

FAL_KEY = os.getenv("FAL_KEY")
FAL_TIMEOUT_SECONDS = 300
FAL_IMAGE_GENERATION_CONCURRENCY = 20
FAL_PERSON_PROMPT_MODEL = "openrouter/router/vision"
FAL_PERSON_PROMPT_VLM = "google/gemini-3-flash-preview"
FAL_TEXT_PROMPT_MODEL = "openrouter/router"
FAL_TEXT_PROMPT_LLM = "google/gemini-3-flash-preview"
FAL_TEXT_PROMPT_TEMPERATURE = float(os.getenv("FAL_TEXT_PROMPT_TEMPERATURE", "0.9"))
# Vision check that every image rendered from a concept's reference still shows that concept; failures are
# re-rendered up to this many times before the concept is rejected.
IMAGE_SYNTH_QA_RETRIES = int(os.getenv("IMAGE_SYNTH_QA_RETRIES", "2"))
IMAGE_SYNTH_CONCEPT_ATTEMPTS = int(os.getenv("IMAGE_SYNTH_CONCEPT_ATTEMPTS", "3"))
FAL_AVATAR_MODEL = "fal-ai/nano-banana-2/edit"
FAL_STYLE_MODEL_NANO_BANANA_2 = "fal-ai/nano-banana-2"
FAL_STYLE_MODEL_GPT_IMAGE_2 = "openai/gpt-image-2"
FAL_IMAGE_MODELS = (FAL_STYLE_MODEL_NANO_BANANA_2, FAL_STYLE_MODEL_GPT_IMAGE_2)
FAL_GPT_IMAGE_2_QUALITY = "medium"
FAL_NANO_BANANA_RESOLUTION = "1K"
FAL_IMAGE_OUTPUT_FORMAT = "png"
IDEOGRAM_MAGIC_PROMPT_API_KEY = os.getenv("IDEOGRAM_API_KEY") or os.getenv("MAGIC_PROMPT_API_KEY")
IDEOGRAM_MAGIC_PROMPT_URL = "https://api.ideogram.ai/v1/ideogram-v4/magic-prompt"
IDEOGRAM_MAGIC_PROMPT_TIMEOUT_SECONDS = 120
IDEOGRAM_MAGIC_PROMPT_CONCURRENCY = 1

PROMPT_GEN_ENDPOINT = "https://llm.chutes.ai/v1/chat/completions"
IMAGE_GEN_ENDPOINT = "https://image.chutes.ai/generate"
NINETEEN_API_KEY = os.getenv("NINETEEN_API_KEY")

# Degenerate-dataset filtering (see _is_dataset_degenerate). Only losses from the last
# DEGENERATE_LOSS_LOOKBACK_DAYS count — older ones predate the current eval methodology.
DEGENERATE_LOSS_LOOKBACK_DAYS = 90
DEGENERATE_COLLAPSE_LOSS = 0.01
# DPO pairs that are trivially separable bottom out around 0.02-0.05 rather than collapsing to 0,
# so the generic floor never fires for them and boss rounds kept drawing near-zero-loss datasets.
DEGENERATE_DPO_COLLAPSE_LOSS = 0.05
DEGENERATE_INSTRUCT_MAX_BEST_LOSS = 2.0
# Around ln(2) ~= 0.6931: the DPO loss of a model making random preference predictions.
DEGENERATE_DPO_NOISE_BAND = (0.68, 0.71)

NEAR_DUP_HISTORY_LOOKBACK_DAYS = 180

MIN_NUM_REWARD_FUNCTIONS = 2
MAX_NUM_REWARD_FUNCTIONS = 4

# Affine GRPO task (create_affine_grpo_task). When set, every task uses this content service build instead of the latest:
# the data stays fixed while Affine publishes nothing new (frozen at build 8, affine-grpo:r000286:b104:build8, on
# 2026-12-22 after Affine finished their 8B run). A pinned build is not checked for staleness. None uses the latest build.
AFFINE_GRPO_PINNED_BUILD_ID: int | None = 8
# Unpinned: a build the content service has confirmed as the newest possible (its checked_at) within this many hours is
# fresh. built_at may be older: the service rebuilds only when Affine publishes a new batch or draws a newer round. The
# service's worker checks every hour, so 6 h is several missed runs in a row: an Affine or worker outage, not one slow run.
AFFINE_GRPO_MAX_CHECK_AGE_HOURS = 6
# A build checked longer ago is stale but still used, with an alert, up to this age: an Affine outage keeps the last
# good build served, and its train file and test pool still exclude each other, so a stale build is a valid task. Past
# it the data no longer reflects Affine's current pool, and the task is refused (the round holds).
AFFINE_GRPO_MAX_STALE_DAYS = 14
# A refused build is retried every cycle; its hold alert is repeated at most this often, per build: often enough that a
# round held overnight is not forgotten, rarely enough that a long Affine outage does not flood the channel.
AFFINE_GRPO_HOLD_ALERT_INTERVAL_HOURS = 6
# Tasks created from one build within AFFINE_GRPO_PREP_FAILURE_WINDOW_DAYS that may fail prep before the build is
# refused. A task cannot be redrawn: its replacement is the same build again, so a failure that is a property of the
# build would otherwise re-create the identical task forever. Two allows one replacement after a failure that was not the
# build's (a prep worker dying); past it the round holds with an alert until a newer build or the failures age out.
AFFINE_GRPO_MAX_PREP_FAILURES_PER_BUILD = 2
# Only failures of tasks created this recently count. Shorter than a week, so one week's failures never hold the next
# week's round 3 when the same build is used again (a pinned build is used every week).
AFFINE_GRPO_PREP_FAILURE_WINDOW_DAYS = 5
# The eligible test pool must hold at least a full test sample, so every task scores the same number of prompts.
AFFINE_GRPO_MIN_TEST_PROMPTS = GRPO_ROLLOUT_TEST_SAMPLE_ROWS
# Prompts whose rollouts have both passing and failing rewards carry the GRPO learning signal (an all-pass or all-fail
# group has zero advantage). The floor sits well under the ~6,200 a full build has, so it refuses a broken build (a failed
# answer join or a missing batch archive collapses the count), not an ordinary dip.
AFFINE_GRPO_MIN_MIXED_REWARD_PROMPTS = 1_000
# Affine's system instruction for every math prompt, verbatim (MANDATE in Affine's v2/sn120_v2/gpu/batch.py).
AFFINE_GRPO_SYSTEM_PROMPT = (
    "Solve the math problem. Reason step by step in plain text, then end your response with the final answer "
    "in `\\boxed{}`. Emit exactly one `\\boxed{}` block and nothing after it."
)

# Verifiable maths GRPO task (create_verifiable_grpo_task): prompts with gold answers that the content service collects
# from many Hugging Face maths datasets. When set, every task uses this build instead of the latest; a pinned build is not
# checked for staleness. None uses the latest build.
VERIFIABLE_GRPO_PINNED_BUILD_ID: int | None = None
# The kind of build this task is made from: maths only (rows with answer options are dropped by the service).
VERIFIABLE_GRPO_BUILD_KIND = "maths"
# Unpinned: a build the service confirmed as its newest (checked_at) within this many hours is fresh. The source datasets
# change rarely, so an older check is a worker outage, not old data: a stale build is used with an alert up to
# VERIFIABLE_GRPO_MAX_STALE_DAYS, then refused (round 3 then plays the Affine task).
VERIFIABLE_GRPO_MAX_CHECK_AGE_HOURS = 24
VERIFIABLE_GRPO_MAX_STALE_DAYS = 14
# As AFFINE_GRPO_MAX_PREP_FAILURES_PER_BUILD and AFFINE_GRPO_PREP_FAILURE_WINDOW_DAYS: a build whose tasks keep failing prep
# is refused, since a new task from it would be the same task.
VERIFIABLE_GRPO_MAX_PREP_FAILURES_PER_BUILD = 2
VERIFIABLE_GRPO_PREP_FAILURE_WINDOW_DAYS = 5
# The test pool must hold a full test sample, so every task scores the same number of prompts, and the train file enough
# prompts for a GRPO run; a build under either is broken, not small.
VERIFIABLE_GRPO_MIN_TEST_PROMPTS = GRPO_ROLLOUT_TEST_SAMPLE_ROWS
VERIFIABLE_GRPO_MIN_TRAIN_ROWS = 5_000
# The system message of every prompt: one final answer in one box, the form verifiable_math_reward grades.
VERIFIABLE_GRPO_SYSTEM_PROMPT = (
    "Solve the math problem. Reason step by step in plain text, then end your response with the final answer "
    "in `\\boxed{}`. Emit exactly one `\\boxed{}` block and nothing after it. If the problem asks for several values, "
    "put all of them in that one box, separated by commas."
)
