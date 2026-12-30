from datetime import date

from core.constants.environments import TrainingStartPoint
from core.models.image_models import IMAGE_MODEL_CAPABILITIES
from core.models.image_models import ImageModelType
from core.models.image_models import ImageTrainingMode
from core.models.quant_models import LAUNCH_QUANT_FORMATS
from core.models.quant_models import AnyQuantFormat
from core.models.quant_models import QuantGgufFormat
from core.models.quant_models import QuantKind
from core.models.quant_models import QuantMixedFormat
from core.models.quant_models import QuantMlxFormat
from core.models.task_models import QUANT_TASK_TYPES
from core.models.task_models import TaskType
from core.models.tournament_models import TournamentType
from validator.tournament.models import BOSS_ROUND_SEED_ROLES
from validator.tournament.models import QUANT_SLOT_SPECS
from validator.tournament.models import ChunkScheme
from validator.tournament.models import ImageRoundSpec
from validator.tournament.models import QuantDrawKind
from validator.tournament.models import QuantKindOption
from validator.tournament.models import QuantRoundSpec
from validator.tournament.models import QuantSourceSlot
from validator.tournament.models import SeedRole
from validator.tournament.models import TextRoundSpec


TOURNAMENT_INTERVAL_HOURS = 120

# A runner-up holds their base-pool share only until the next tournament's
# results replace the standings: one interval plus roughly the run itself.
RUNNER_UP_EMISSION_DAYS = 7

# Tournament scheduling settings: Monday UTC, text 08:00, compression 10:00, image 12:00.
# Quant starts after text because it compresses the text boss's models.
# A tournament opens only at that designated time. A late scheduler may still open it for
# TOURNAMENT_START_DELAY_TOLERANCE_HOURS afterwards; after that it waits until the next week.
# The first tournament of a type uses the same window.
TOURNAMENT_SCHEDULE_TEXT_DAY_OF_WEEK = 0
TOURNAMENT_SCHEDULE_TEXT_HOUR = 8
TOURNAMENT_SCHEDULE_IMAGE_DAY_OF_WEEK = 0
TOURNAMENT_SCHEDULE_IMAGE_HOUR = 12
TOURNAMENT_SCHEDULE_QUANT_DAY_OF_WEEK = 0
TOURNAMENT_SCHEDULE_QUANT_HOUR = 10
TOURNAMENT_START_DELAY_TOLERANCE_HOURS = 1
# Types the scheduler does not open a new tournament for. A tournament of a paused type that is already pending or
# active runs to completion, and the last completed one stays the source of that type's champion. Image is paused; to
# resume it, remove it from this set (and give it a pool again: validator.scoring.constants.EMISSION_IMAGE_SHARE).
PAUSED_TOURNAMENT_TYPES: frozenset[TournamentType] = frozenset({TournamentType.IMAGE})

# Every tournament (any type) is expected to be completed by this day/hour, independent of
# training time, GPU availability, and round reverts during the week. Completion is a manual
# step (see advance_tournament's "update DB manually" note), so this deadline only drives the
# Discord reminder below - it never forces a tournament to finish.
TOURNAMENT_DEADLINE_DAY_OF_WEEK = 4  # Friday
TOURNAMENT_DEADLINE_HOUR = 14
TOURNAMENT_DEADLINE_ALERT_MINUTES_BEFORE = 30

# Tournament start requirements
MIN_MINERS_FOR_TOURN = 4  # text, quant and image minimum

# Boss round historical task selection
BOSS_ROUND_HISTORICAL_START_DATE = date(2025, 6, 1)
BOSS_ROUND_HISTORICAL_END_DATE = date(2025, 8, 1)
MIN_SUCCESSFUL_SCORES_FOR_HISTORICAL_TASK = 2

MAX_TRAINING_ATTEMPTS = 2

# Smart prioritization thresholds for task fetching
PENDING_QUEUE_THRESHOLD_PER_TYPE = 8  # Fetch tournament tasks when pending per type < this
PENDING_QUEUE_THRESHOLD_FOR_BENCHMARK = 5  # Fetch benchmark tasks when pending < this

# Orchestrator cycle intervals (in seconds)
FETCH_TASKS_CYCLE_INTERVAL = 60  # 1 minute for testing
PROCESS_PENDING_TASKS_CYCLE_INTERVAL = 60
MONITOR_TRAINING_TASKS_CYCLE_INTERVAL = 60
MOVE_COMPLETED_TASKS_CYCLE_INTERVAL = 60
QUANT_DECODE_REPOLL_CYCLE_INTERVAL = 60
PERIODIC_GPU_AVAILABILITY_UPDATE_INTERVAL = 60
MODEL_PREP_CYCLE_INTERVAL = 30
# Freeform publication reconcile. Slow on purpose: every failing item re-downloads GBs from MinIO and re-alerts Discord.
FREEFORM_PUBLICATION_RECONCILE_INTERVAL = 3600
MODEL_PREP_GPU_RESERVE_HOURS = 1.0

# Reject a task whose dataset near-duplicate rate (from baseline_stats) is at or above this
# fraction. Only applies to text tasks (instruct/dpo/grpo); env tasks have no dataset stats.
MAX_NEAR_DUPLICATE_RATE = 0.15

TOURNAMENT_PENDING_CYCLE_INTERVAL = 60  # 1 minute
TOURNAMENT_ACTIVE_CYCLE_INTERVAL = 60
WINNER_UPLOAD_RETRY_INTERVAL = 900
TOURNAMENT_PENDING_ROUND_CYCLE_INTERVAL = 60


# Retry intervals (in seconds)
TRAINING_START_RETRY_INTERVAL = 1 * 60  # 1 minute
IMAGE_TASK_CREATION_MAX_ATTEMPTS = 5
IMAGE_TASK_CREATION_RETRY_DELAY_SECONDS = 30

# Dstack orchestrator retry settings
DSTACK_RETRY_DELAY_MINUTES = 30
DSTACK_MAX_RETRIES = 3

# Dstack regions
DSTACK_IMAGE_REGIONS = ["CA-MTL-3", "CA-MTL-1", "AP-JP-1", "US-KS-2", "US-GA-2", "US-CA-2", "EUR-IS-1", "US-MO-1"]
DSTACK_TEXT_REGIONS = ["CA-MTL-1", "AP-JP-1", "US-KS-2", "US-GA-2", "US-CA-2", "EUR-IS-1", "US-MO-1"]

# Trainer requests
TRAINER_HTTP_TIMEOUT = 30.0  # seconds
# Grace period after GPU reservation before trusting trainer "available" reports.
# Covers the gap between dispatch and container startup (clone, docker build, etc).
GPU_RESERVATION_GRACE_PERIOD_SECONDS = 10 * 60  # 10 minutes
EXPECTED_TRAINING_START_MESSAGE = "Started Training!"
NO_RETRY_RESULT = "No Retry"


# Tournament structure constants
MAX_NUMBER_OF_MINERS_FOR_KNOCKOUT_ROUND = 8
EXPECTED_GROUP_SIZE = 32
MIN_GROUP_SIZE = 20

# Multi-match round-1 format. Text and image round 1 are always a single group
# that plays SMALL_TOURNAMENT_GROUP_TASKS matches, and only the best
# SMALL_TOURNAMENT_ADVANCE advance into the knockout that decides the boss
# challenger.
SMALL_TOURNAMENT_GROUP_TASKS = 3
SMALL_TOURNAMENT_ADVANCE = 2

TOURNAMENT_PARTICIPANT_PING_BATCH_SIZE = 50
# The pending loop runs every TOURNAMENT_PENDING_CYCLE_INTERVAL; a tournament short of miners only re-pings the
# network this often, so a thin tournament neither blocks the others nor hammers every miner every minute.
TOURNAMENT_PARTICIPANT_RETRY_INTERVAL_SECONDS = 30 * 60
# Boss decoder snapshot: a transient failure (clone timeout, MinIO) is retried a couple of times in place, then by the
# pending loop no more often than the cooldown. A boss with genuinely no usable decoder is never retried.
BOSS_DECODER_SNAPSHOT_ATTEMPTS = 2
BOSS_DECODER_SNAPSHOT_RETRY_SLEEP_SECONDS = 20
BOSS_DECODER_REPAIR_COOLDOWN_SECONDS = 10 * 60
DEFAULT_PARTICIPANT_REPO = "https://github.com/rayonlabs/G.O.D"
DEFAULT_PARTICIPANT_COMMIT = "8631451156e2915070f77e5547ca0d5ed3d0eb8a"

LATEST_TOURNAMENTS_CACHE_TTL = 3600
LATEST_TOURNAMENTS_CACHE_KEY = "latest_tournaments_details"
# Per-miner boss comparisons of a finished round, cached in Redis. Bump the version whenever the stored shape changes so
# entries of the old shape are never served.
BOSS_COMPARISONS_REDIS_PREFIX = "boss_comparisons"
BOSS_COMPARISONS_SCHEMA_VERSION = 3

CLAUDE_REPO_DIFF_MODEL = "claude-sonnet-4-5"  # env override: LLM_DIFF_REPORT_MODEL
CLAUDE_REPO_DIFF_MAX_TURNS = 30
CLAUDE_REPO_DIFF_MAX_BUDGET_USD = 2
CLAUDE_REPO_DIFF_MAX_FOCUS_FILES = 180

TOURN_DEDUP_ENABLED = True
TOURN_DEDUP_CLAUDE_MODEL = "claude-opus-5-5"  # env override: LLM_REVIEW_MODEL
# Tried in order when the review model keeps answering with a transient error (503 routing_unavailable, 529, ...).
# env override: LLM_REVIEW_FALLBACK_MODELS (comma-separated; "none" turns fallback off)
TOURN_REVIEW_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7")
TOURN_DEDUP_CLAUDE_MAX_TURNS = 60
TOURN_DEDUP_CLAUDE_MAX_BUDGET_USD = 15
TOURN_DEDUP_CONCURRENCY = 8

# Tournament task allocation
TEXT_TASKS_PER_GROUP = 1
IMAGE_TASKS_PER_GROUP = 1

# Image R1 has one smaller text-to-image task for each family. Thirty source
# pairs map to at most three test images and at most 0.75 competition hours.
ROUND_ONE_IMAGE_MODEL_TYPES = (
    ImageModelType.Z_IMAGE,
    ImageModelType.FLUX2_KLEIN_4B,
    ImageModelType.MOSS_IMAGE_BASE,
)
ROUND_ONE_IMAGE_TRAINING_MODE = ImageTrainingMode.TEXT_TO_IMAGE
ROUND_ONE_IMAGE_MAX_SYNTH_PAIRS = 30

# Text R1 instruct tasks keep the throughput-based hours formula unchanged.
# A draw longer than this is discarded and another task is created (creation
# estimate, and again after model prep from measured tokens). Hours are never
# shortened to fit.
ROUND_ONE_TEXT_MAX_TRAINING_HOURS = 2.5

ROUND_TWO_IMAGE_MODEL_TYPES = (
    ImageModelType.QWEN_IMAGE,
    ImageModelType.KREA2,
    ImageModelType.QWEN_IMAGE_EDIT_2511,
    ImageModelType.HIDREAM_O1,
)
ROUND_TWO_IMAGE_TASK_SPECS: tuple[tuple[ImageModelType, ImageTrainingMode], ...] = tuple(
    (model_type, mode)
    for model_type in ROUND_TWO_IMAGE_MODEL_TYPES
    for mode in sorted(IMAGE_MODEL_CAPABILITIES[model_type], key=lambda value: value.value)
)

# Final boss-round mix: explicit (model, mode) slots. Length must match FINAL_ROUND_IMAGE_TASKS.
FINAL_ROUND_IMAGE_TASK_SPECS: tuple[tuple[ImageModelType, ImageTrainingMode], ...] = (
    (ImageModelType.FLUX2_KLEIN_4B, ImageTrainingMode.EDIT),
    (ImageModelType.HIDREAM_O1, ImageTrainingMode.EDIT),
    (ImageModelType.MOSS_IMAGE_BASE, ImageTrainingMode.EDIT),
    (ImageModelType.KREA2, ImageTrainingMode.TEXT_TO_IMAGE),
    (ImageModelType.HIDREAM_O1, ImageTrainingMode.TEXT_TO_IMAGE),
    (ImageModelType.MOSS_IMAGE_BASE, ImageTrainingMode.TEXT_TO_IMAGE),
)
FINAL_ROUND_IMAGE_TASKS = len(FINAL_ROUND_IMAGE_TASK_SPECS)

# Explicit text boss-round mix; FINAL_ROUND_TEXT_TASKS below = these + continuous-SFT.
# One of the 3 instruct-text tasks is always forced onto a large model (see
# BOSS_ROUND_LARGE_INSTRUCT_MIN/MAX_SIZE_B below); the other tasks draw from the standard pool.
FINAL_ROUND_TEXT_TASK_DISTRIBUTION: dict[TaskType, int] = {
    TaskType.INSTRUCTTEXTTASK: 3,
    TaskType.DPOTASK: 1,
    TaskType.GRPOTASK: 1,
}

# One boss-round instruct-text task is always forced onto a model in this size band,
# instead of the normal standard-pool draw. Augmentation is skipped for this slot:
# publishing a full 70B copy during model-prep regularly exceeds the prep timeout.
# Prep-failure replacement redraws from this same band (it does not pin the failed model).
BOSS_ROUND_LARGE_INSTRUCT_MIN_SIZE_B = 30.0
BOSS_ROUND_LARGE_INSTRUCT_MAX_SIZE_B = 72.0

# DPO and GRPO tasks draw models no larger than this, replacements included.
PREFERENCE_TASK_MAX_SIZE_B = 8.0

# The Affine GRPO task (create_affine_grpo_task) always trains this model: Affine's r000030 head as a text-only
# Qwen3_5ForCausalLM (the vision tower dropped, the language weights unchanged). It is never drawn, so the size cap
# above does not apply. It trains on a fixed 2xH100 (gpu_requirements), not the 4xH100 its doubled GRPO size would give.
AFFINE_GRPO_MODEL_ID = "gradients-io-tournaments/affine-challenge-starting-point"

# --- Continuous-SFT boss task ---------------------------------------------------------------
# Chat-SFT lineages carried across tournaments; each round trains the next stage-1 chunk from the
# lineage's previous winner (or seed on first run).
#
# CONTINUOUS_SFT_LINEAGES maps lineage slug (the continuous_sft_state PK, encoded into the task ds
# for carry-forward routing) -> seed model, from which eval reads the tokenizer + chat template.
# Seeds must be standard architectures: eval and model-prep load miner-controlled repos with
# trust_remote_code off, so a custom-arch seed would not load.
# New slug on purpose: the retired `qwen` row still holds the old Qwen3-8B-Base winner, and
# reusing that slug would resume it. A slug with no continuous_sft_state row starts at this seed, chunk 0.
CONTINUOUS_SFT_LINEAGES: dict[str, str] = {
    "qwen3-8b": "Qwen/Qwen3-8B-Base",
}
FINAL_ROUND_CONTINUOUS_SFT_TASKS = len(CONTINUOUS_SFT_LINEAGES)

# Derived so the boss-round completeness gate (task_creator) matches the real mix: a content-service
# failure dropping one lineage would otherwise weaken the "win all continuous-SFT tasks" dethrone rule.
FINAL_ROUND_TEXT_TASKS = sum(FINAL_ROUND_TEXT_TASK_DISTRIBUTION.values()) + FINAL_ROUND_CONTINUOUS_SFT_TASKS

# ds field is encoded as "{prefix}:{lineage}:{label}" so the completion hook can recover lineage.
CONTINUOUS_SFT_DS_PREFIX = "continuous-sft"


def continuous_sft_ds(lineage: str, label: str) -> str:
    """Encode the lineage slug into a continuous-SFT task ds field."""
    return f"{CONTINUOUS_SFT_DS_PREFIX}:{lineage}:{label}"


def continuous_sft_lineage_from_ds(ds: str | None) -> str | None:
    """Recover the lineage slug from a continuous-SFT task ds, or None if ds isn't one."""
    if not ds:
        return None
    parts = ds.split(":", 2)
    if len(parts) >= 2 and parts[0] == CONTINUOUS_SFT_DS_PREFIX:
        return parts[1]
    return None


def is_continuous_sft_task(task) -> bool:
    """True if a task is a continuous-SFT boss task (CHATTASK + CONTINUOUS_SFT start point)."""
    return task.task_type == TaskType.CHATTASK and task.training_start_point == TrainingStartPoint.CONTINUOUS_SFT


def continuous_sft_seed_repo(lineage: str | None) -> str | None:
    """The lineage's immutable seed model; eval pins the tokenizer/chat template here. None otherwise."""
    return CONTINUOUS_SFT_LINEAGES.get(lineage) if lineage else None


def continuous_sft_seed_repo_for_ds(ds: str | None) -> str | None:
    """Seed model for a task's ds (pins the eval tokenizer); None for non-continuous tasks."""
    return continuous_sft_seed_repo(continuous_sft_lineage_from_ds(ds))


# Fixed training budget: every continuous-SFT task gets exactly this many hours, pinned as both floor and
# cap after prep (compute_hours_from_baseline_stats ignores the measured stats for these tasks). GPUs stay
# a forced 2xH100 (gpu_requirements.py).
CONTINUOUS_SFT_TRAINING_HOURS = 3.0

# The chunk scheme of every continuous-SFT task this code creates; its train_index counts chunks of that scheme.
CONTINUOUS_SFT_CHUNK_SCHEME = ChunkScheme.V2

# The content service serves chunk train_index % CONTINUOUS_SFT_NUM_CHUNKS (its CONTINUOUS_SFT_NUM_CHUNKS; keep the two
# equal). Chunks in CONTINUOUS_SFT_SKIPPED_CHUNKS are never trained on: a task whose cursor lands on one takes the next
# chunk that is not skipped. Chunk 13 holds conversations of over 110k tokens that a 2xH100 run cannot fit.
CONTINUOUS_SFT_NUM_CHUNKS = 16
CONTINUOUS_SFT_SKIPPED_CHUNKS: frozenset[int] = frozenset({13})


def continuous_sft_usable_train_index(train_index: int) -> int:
    """The first train_index at or after train_index whose chunk is not skipped."""
    if any(not 0 <= chunk < CONTINUOUS_SFT_NUM_CHUNKS for chunk in CONTINUOUS_SFT_SKIPPED_CHUNKS):
        raise ValueError(f"skipped continuous-SFT chunks must be in 0..{CONTINUOUS_SFT_NUM_CHUNKS - 1}")
    if len(CONTINUOUS_SFT_SKIPPED_CHUNKS) >= CONTINUOUS_SFT_NUM_CHUNKS:
        raise ValueError("every continuous-SFT chunk is skipped")
    while train_index % CONTINUOUS_SFT_NUM_CHUNKS in CONTINUOUS_SFT_SKIPPED_CHUNKS:
        train_index += 1
    return train_index


def continuous_sft_starts_new_pass(cursor: int, train_index: int) -> bool:
    """True when train_index (the usable index a task trains on) is in a later pass over the chunks than the last chunk
    the lineage trained on (cursor - 1): the cursor wrapped, so the task trains the lineage's seed model again, not the
    last winner. False on the first run (cursor 0), which trains the seed anyway."""
    return cursor > 0 and train_index // CONTINUOUS_SFT_NUM_CHUNKS > (cursor - 1) // CONTINUOUS_SFT_NUM_CHUNKS


# Knockout round task counts
KNOCKOUT_PAIR_TASKS = 1

# Model size constants (in billions)
DEFAULT_MODEL_MIN_SIZE_B = 1
DEFAULT_MODEL_MAX_SIZE_B = 10
MODEL_SIZE_RANGE_MULTIPLIER_MIN = 0.8
MODEL_SIZE_RANGE_MULTIPLIER_MAX = 1.2

# Model parameter conversion
MODEL_PARAMS_TO_BILLIONS = 1e9

# Margin a challenger must beat the boss by to win a boss-round task (text/image
# only; env uses PVP_WIN_PCT_THRESHOLD). Applied additively on the boss score's
# magnitude (see challenger_beats_boss) so it stays correct for negative/zero GRPO
# rewards. Also used by the emission projection and boss-round analytics so they
# agree with crowning. See challenger_beats_boss in thresholds.py.
BOSS_ROUND_WIN_MARGIN = 0.01

# Paired per-example boss-round gate for log-likelihood losses (instruct, chat, DPO). A relative
# margin is the wrong scale for a log-likelihood loss: a difference of D nats is D nats of evidence
# whether the loss is 0.02 or 2.0, so `abs(boss) * 1%` collapses to nothing
# exactly where the task is most saturated. Worse, a scalar mean carries no information about its
# own uncertainty, so no threshold on it can separate a real win from held-out sampling noise.
#
# Instead both models are scored on the identical held-out set and compared example by example.
# Example difficulty dominates the variance in both losses and cancels in the pairing.
# See compare_paired_losses in thresholds.py.

# Per-example gap below which neither side won that example. 0.01 nats ~= 1% more probability
# assigned to it — trivial. Without a dead zone the win count is decided at the 5th decimal.
BOSS_ROUND_TIE_DEADZONE_NATS = 0.01
# Challenger must win this share of *decided* examples, at the bootstrap lower bound - so the
# observed rate has to run a little above it. Not a noise threshold: at ~1000 examples the standard
# error on a win rate is ~1.6%, and the bootstrap below is what handles noise. This is the policy
# statement of how much more *consistent* a challenger has to be.
#
# It deliberately does not carry the "never weaker than the old rule" job - the mean-gap floor
# below does that, since it scales to the old relative margin on high-loss tasks. That leaves this
# free to be tuned for consistency alone. A genuinely better model with a wide per-example spread
# can sit near 55% and still be the better model; demanding much more of it selects for
# low-variance submissions rather than good ones.
#
# Provisional - see the win-rate logging in round_results.py, which records the observed rate on
# every task, won or lost, so this can be recalibrated against real matchups rather than reasoning.
BOSS_ROUND_MIN_WIN_RATE = 0.55
# Challenger must also be better on average by this much, so it cannot win on a majority of
# hairline examples while being materially worse where it loses. Deliberately the same value as
# the tie dead zone: that constant already defines the smallest per-sample difference the rule
# treats as meaningful, and a second, larger answer to the same question is what made a model
# better by 0.011 nats on ALL 800 samples - 100% win rate - lose the task.
#
# Calibrated against 62 boss-round text tasks over 120 days, where the median separation between
# the two competitors was 0.0094 nats: at 0.02 only a quarter of matchups were close enough to
# even be winnable, which compounded over 4-of-5 tasks makes the crown near-permanent.
#
# Saturated tasks stay unwinnable through the dead zone rather than through this floor - at losses
# around 0.02 essentially no per-sample difference clears 0.01, so nothing is decided.
BOSS_ROUND_MIN_MEAN_GAP_NATS = 0.01
# Below this many decided examples the task cannot distinguish the two models. Saturated tasks
# land here naturally. Interlocks with the bootstrap: at exactly this many decided examples
# the standard error is ~5%, so a bare 65% will fail the bound and a much larger observed margin
# is needed — the gate is automatically stricter when it has less to go on.
# Both statistics must clear their bar at this one-sided bootstrap bound, not on the point estimate.
BOSS_ROUND_BOOTSTRAP_CONFIDENCE = 0.99
BOSS_ROUND_BOOTSTRAP_RESAMPLES = 10_000
# Fixed so two validators scoring the same boss round always agree. Never vary this.
BOSS_ROUND_BOOTSTRAP_SEED = 20260808
# Task types whose loss is a log-likelihood, and so eligible for the paired gate in nats. A GRPO task
# scored on its own (GRPO_PAIRED_TASK_TYPES below) has its own paired rule in points of score; a GRPO
# task scored within its batch, and env scores, are on an arbitrary scale and keep the relative margin.
# CHATTASK is here because the continuous-SFT boss tasks are ChatRawTask and route to the instruct
# evaluator - and they carry the "challenger must win EVERY continuous-SFT task" dethrone gate, so
# leaving them on the relative margin would leave the strictest rule resting on the weakest test.
PAIRED_BOSS_ROUND_TASK_TYPES = (TaskType.INSTRUCTTEXTTASK, TaskType.DPOTASK, TaskType.CHATTASK)
# Task types with a paired per-prompt rule in points of score (thresholds.PASS_RATE_RULE): a GRPO task that is scored
# absolutely (validator.tasks.models.is_absolutely_scored_grpo) stores, per model, 1 - each prompt's mean sample score,
# with no dead zone between the two sides. A GRPO task scored within its batch stores no such vector.
GRPO_PAIRED_TASK_TYPES = (TaskType.GRPOTASK,)


def expected_boss_round_task_count(tournament_type: TournamentType) -> int:
    """How many tasks a boss round is built with, for the types that can draw. 0 for the rest.

    Only text and quant qualify: PAIRED_BOSS_ROUND_TASK_TYPES is text-only, so image and environment boss
    rounds are decided on the relative margin, which has no draw. They return 0 and every
    draw-related rule keyed off this value stays switched off for them - in particular the dethrone
    bar keeps deriving from their own resolved task count, unchanged by any of this.

    Two uses, both needing the round's *built* size rather than its current one: capping deciders
    (a round holding more tasks than this has already had them, and prep-failure replacement swaps
    tasks without changing the count), and pinning the dethrone bar so a drawn task cannot lower it.
    """
    if tournament_type == TournamentType.QUANT:
        return FINAL_ROUND_QUANT_TASKS
    return FINAL_ROUND_TEXT_TASKS if tournament_type == TournamentType.TEXT else 0


# Obfuscation detection constants
OBFUSCATION_DETECTION_PATH = "./validator/tournament/obfuscation_detection/anti_obfuscation"

# Round Sanity Check
PERCENTAGE_OF_TASKS_SHOULD_BE_SUCCESS = 0.5

# Tournament participation fees (in RAO)
TOURNAMENT_TEXT_PARTICIPATION_FEE_RAO = 300_000_000  # 0.3 TAO = 300,000,000 RAO
TOURNAMENT_IMAGE_PARTICIPATION_FEE_RAO = 200_000_000  # 0.2 TAO = 200,000,000 RAO
TOURNAMENT_QUANT_PARTICIPATION_FEE_RAO = 250_000_000  # 0.25 TAO = 250,000,000 RAO

# Multi-GPU (>1 GPU) tasks must land on high-interconnect trainers (SXM or NVLink):
# split across PCIe GPUs the cross-device traffic bottlenecks and the run stalls/OOMs.
# When True, the scheduler skips PCIe/unknown trainers for >1-GPU requirements and waits
# for a suitable box rather than placing a multi-GPU job somewhere it will struggle.
MULTI_GPU_REQUIRES_HIGH_INTERCONNECT = True


# =====================================================================================================
# Quant tournament
# =====================================================================================================

# Quant tournament rounds. Each of rounds 1-3 is one quant task (one group). Rounds 1 and 2 compress the text boss's model of
# the matching text round: the model the text boss trained on the bound text tournament's text_r1 seed task, and its text_r2
# model. Round 3 is the Affine task (affine_quant.py), self-contained on Affine-I-9B; it compresses the text_r3 model only
# after the Affine fallback. Every miner compresses that one model, and so does the quant boss: the task is the round's
# quant seed, which the boss trains as soon as the source model lands (the Affine seed has none to wait for).
# Advancement is the average rank over every round played, ranks within the surviving challenger cohort (the boss never
# takes a slot); round 3 is always played, even by a lone survivor of round 2, and its winner plays the boss round.
QUANT_ROUND_PLAN = (
    QuantRoundSpec(
        round_number=1,
        slot=QuantSourceSlot.R1,
        input_role=QUANT_SLOT_SPECS[QuantSourceSlot.R1].text_role,
        advance=8,
    ),
    QuantRoundSpec(
        round_number=2,
        slot=QuantSourceSlot.R2,
        input_role=QUANT_SLOT_SPECS[QuantSourceSlot.R2].text_role,
        advance=4,
    ),
    QuantRoundSpec(
        round_number=3,
        slot=QuantSourceSlot.R3,
        input_role=QUANT_SLOT_SPECS[QuantSourceSlot.R3].text_role,
        advance=1,
    ),
)
QUANT_ROUND_ONE_ADVANCE = QUANT_ROUND_PLAN[0].advance
QUANT_ROUND_TWO_ADVANCE = QUANT_ROUND_PLAN[1].advance
QUANT_ROUND_THREE_ADVANCE = QUANT_ROUND_PLAN[2].advance
# Pause before re-listing a round-2 quant input repo after a hub error, so a transient one can clear.
QUANT_INPUT_LISTING_RETRY_DELAY_SECONDS = 5
# Salts the per-round seed that breaks group-standing ties left after average rank, most-recent-round rank and summed gap.
# Every validator derives the same seed from the round id; bump the version to reshuffle all rounds.
R2_TIEBREAK_SEED_SALT = "quant-r2-tiebreak-v1"

# The quant boss round is four compression tasks: the text boss's round-2 model twice, its round-3 model and its continuous
# model (BOSS_ROUND_SEED_ROLES; tournaments created before had the continuous model twice and the R2 model once). The quant
# boss trains its four entries as soon as each source model has landed (they are seed tasks); the challenger trains the same
# tasks in the boss round and compresses the same model. The crown is decided over these four and rounds 1-3 (crown.py). Each
# task draws its kind (quant_kind_draw), so the freeform / fixed split varies by tournament; the crown rule decides each task
# by its own type.
FINAL_ROUND_QUANT_TASKS = len(BOSS_ROUND_SEED_ROLES)

# A tournament type with no completed tournament of its own takes its first boss from the latest completed tournament of the
# mapped type. After its first completed tournament the mapping is never consulted again.
BOSS_SEED_TOURNAMENT_TYPE: dict[TournamentType, TournamentType] = {TournamentType.QUANT: TournamentType.TEXT}

# ---- Kind draw (quant_kind_draw.py) ----
# Every compression tournament draws the kind of every compression slot (free, fixed, mixed, MLX or GGUF) per tournament.
# The slots that draw a kind: every slot a quant tournament creates a task for, in draw order (rounds 1-3, then the boss
# round). Written out, never derived: the draw goes slot by slot, so reordering would change the tasks of running
# tournaments. Add new slots at the end. There are at least as many slots as kinds, so the first pass of the draw gives
# every tournament each kind once, and so at least one free task.
QUANT_KIND_DRAW_SLOTS: tuple[QuantSourceSlot, ...] = (
    QuantSourceSlot.R1,
    QuantSourceSlot.R2,
    QuantSourceSlot.R3,
    QuantSourceSlot.BOSS_R2_FREEFORM,
    QuantSourceSlot.BOSS_R3_FIXED,
    QuantSourceSlot.BOSS_CONTINUOUS_FREEFORM,
    QuantSourceSlot.BOSS_R2_FIXED,
)
# The draw slots of tournaments created before BOSS_R2_FIXED replaced BOSS_CONTINUOUS_FIXED. The draw goes slot by slot,
# so the first six slots draw the same under both; only BOSS_CONTINUOUS_FIXED is drawn over this tuple.
PREVIOUS_QUANT_KIND_DRAW_SLOTS: tuple[QuantSourceSlot, ...] = (
    *QUANT_KIND_DRAW_SLOTS[:-1],
    QuantSourceSlot.BOSS_CONTINUOUS_FIXED,
)

# The slot of every compression tournament that is its Affine task: the miner round 3 task (seed role QUANT_R3). Its
# kind, format and budget are still the slot's draw (quant_kind_draw.quant_slot_draw).
AFFINE_QUANT_SLOT = QuantSourceSlot.R3
# Kinds the Affine slot never draws (quant_kind_draw): a kind its task cannot be graded on. None today: every kind
# generates in vLLM, a GGUF upload after it is decoded to bf16 (evaluators/quant_grade.py, quant_gguf_decode.py). A kind
# added here moves the draws of every tournament whose Affine slot drew it, so a change lands between tournaments.
AFFINE_QUANT_EXCLUDED_KINDS: frozenset[QuantKind] = frozenset()
# The model every Affine task compresses: Affine's published Affine-I-9B at a pinned commit (bf16, multimodal), as a
# text-only bf16 copy in the team org (vision tensors dropped, model.language_model.* renamed model.*, lm_head kept, every
# kept tensor byte-equal to the source; source.json in the repo lists the source files and their sha256). The task refuses
# the copy at any other commit (affine_quant.affine_quant_model).
AFFINE_QUANT_SOURCE_REPO = "affine-sn120/Affine-I-9B"
AFFINE_QUANT_SOURCE_REVISION = "0936636dd1b478cb2e2fd3782b942d7a957be07d"
AFFINE_QUANT_MODEL_REPO = "gradients-io-tournaments/affine-i-9b-text-0936636d"
AFFINE_QUANT_MODEL_REVISION = "d16c6a27f5476a0d15867c0ada59243284fa067d"
# The Affine slot falls back to its normal compression task (a text boss model on the slot's text seed) when its Affine task
# cannot be created (the content service's build or the model is unavailable) this long after the tournament was created.
# Before that a failed draw is retried every cycle. Once the slot holds a normal task it stays normal for the tournament.
AFFINE_QUANT_FALLBACK_AFTER_SECONDS = 6 * 3600
# ... and only once the draw keeps failing: at least this many failed draws in a row, the first at least
# AFFINE_QUANT_FALLBACK_FAILING_SPAN_SECONDS ago, so one blip never drops the Affine task. Counted per process: a restart
# starts the count again (a later fallback, never an earlier one).
AFFINE_QUANT_FALLBACK_MIN_FAILURES = 3
AFFINE_QUANT_FALLBACK_FAILING_SPAN_SECONDS = 3600
# The slot also falls back once this many of its Affine tasks failed prep (PREP_TASK_FAILURE) in the tournament: a prep
# failure that repeats would otherwise replace Affine with Affine until the seed runs out of replacements. An Affine task
# fails prep on a missing build record, too few calibration prompts in the build's test pool, any error loading the
# model's tokenizer or publishing the calibration set, or a data fetch that kept failing for
# validator/lifecycle/constants.py AFFINE_QUANT_PREP_FETCH_MAX_FAILURES attempts. A shorter fetch failure (a hash mismatch
# included) only holds the task PENDING. Two, below the seed's SEED_MAX_REPLACEMENTS + 1 attempts, so the seed's last
# attempt is the normal task and the boss still plays the round.
# The fallback is recorded (quant_affine_fallbacks), so the slot stays normal even if its normal task is then discarded.
AFFINE_QUANT_FALLBACK_PREP_FAILURES = 2


def _whole_bit_option(quant_format: AnyQuantFormat, bits: int) -> QuantKindOption:
    """An option of a whole-bit kind: its width is shared with every other whole-bit kind (2, 3 or 4)."""
    return QuantKindOption(quant_format=quant_format, bit_width=bits, width_key=str(bits))


# The kinds the draw picks from and what each can be drawn as: (named format, bit width). Plain data: a new kind is one
# entry here, nothing else in the draw changes. free has one option with no width.
# The draw is recomputed from these lists (replacements included), so adding, removing or reordering a kind's options
# changes the draws of running tournaments: do it only between tournaments (a test pins the lists).
# A mixed-precision budget is a width of its own (mixed 3.0 does not use up 3-bit).
QUANT_DRAW_KINDS: tuple[QuantDrawKind, ...] = (
    QuantDrawKind(kind=QuantKind.FREE, options=(QuantKindOption(),)),
    QuantDrawKind(
        kind=QuantKind.FIXED,
        options=tuple(_whole_bit_option(quant_format, quant_format.spec().weight_bits) for quant_format in LAUNCH_QUANT_FORMATS),
    ),
    QuantDrawKind(
        kind=QuantKind.MIXED,
        options=tuple(
            QuantKindOption(
                quant_format=quant_format, bit_width=quant_format.spec().max_bits_per_weight, width_key=quant_format.value
            )
            for quant_format in QuantMixedFormat
        ),
    ),
    QuantDrawKind(
        kind=QuantKind.MLX,
        options=tuple(_whole_bit_option(quant_format, quant_format.spec().bits) for quant_format in QuantMlxFormat),
    ),
    QuantDrawKind(
        kind=QuantKind.GGUF,
        options=tuple(_whole_bit_option(quant_format, quant_format.spec().bits) for quant_format in QuantGgufFormat),
    ),
)
# Every kind the draw can give a slot. A text task a compression slot is linked to draws only models at least one of them can
# use; the slot's kind then changes to one that fits (validator/tournament/seed_tasks.py, _draw_instruct).
COMPRESSION_LINKED_KINDS: tuple[QuantKind, ...] = tuple(draw_kind.kind for draw_kind in QUANT_DRAW_KINDS)

# ---- General compression tasks (quant_general.py) ----
# These slots of a quant tournament play general tasks: a base model from GENERAL_QUANT_MODELS on general web text
# (validator/tasks/general_corpus.py) instead of the text boss's model on the text task's data. The slot keeps the kind,
# format and nats budget the kind draw gives it. A slot that already had a text-seed task keeps text seeds.
QUANT_GENERAL_SLOTS: tuple[QuantSourceSlot, ...] = (QuantSourceSlot.R2, QuantSourceSlot.BOSS_R2_FREEFORM)
# The size band in B params each general slot draws its model from: lower bound included, upper bound excluded for the
# round and included for the boss round.
QUANT_GENERAL_MODEL_BANDS_B: dict[QuantSourceSlot, tuple[float, float]] = {
    QuantSourceSlot.R2: (1.5, 4.0),
    QuantSourceSlot.BOSS_R2_FREEFORM: (4.0, 8.25),
}
# The models a general task is drawn from, with their size in B params (hub safetensors totals). Public base and general
# instruct models with standard architectures; each draw still passes the quant shape check, so a model that stops passing
# is skipped. No gated repos: Llama and Gemma come from their ungated unsloth copies. Published in docs/miner_compression.md.
GENERAL_QUANT_MODELS: dict[str, float] = {
    "Qwen/Qwen2.5-1.5B": 1.54,
    "Qwen/Qwen2.5-1.5B-Instruct": 1.54,
    "Qwen/Qwen3-1.7B-Base": 1.72,
    "ibm-granite/granite-3.3-2b-base": 2.53,
    "ibm-granite/granite-3.3-2b-instruct": 2.53,
    "unsloth/gemma-2-2b": 2.61,
    "unsloth/gemma-2-2b-it": 2.61,
    "HuggingFaceTB/SmolLM3-3B-Base": 3.08,
    "HuggingFaceTB/SmolLM3-3B": 3.08,
    "Qwen/Qwen2.5-3B": 3.09,
    "Qwen/Qwen2.5-3B-Instruct": 3.09,
    "unsloth/Llama-3.2-3B": 3.21,
    "unsloth/Llama-3.2-3B-Instruct": 3.21,
    "tiiuae/Falcon3-3B-Base": 3.23,
    "Qwen/Qwen3-4B-Base": 4.02,
    "Qwen/Qwen3-4B": 4.02,
    "mistralai/Mistral-7B-v0.3": 7.25,
    "mistralai/Mistral-7B-Instruct-v0.3": 7.25,
    "allenai/OLMo-2-1124-7B": 7.30,
    "allenai/OLMo-2-1124-7B-Instruct": 7.30,
    "tiiuae/Falcon3-7B-Base": 7.46,
    "Qwen/Qwen2.5-7B": 7.62,
    "Qwen/Qwen2.5-7B-Instruct": 7.62,
    "unsloth/Llama-3.1-8B": 8.03,
    "unsloth/Llama-3.1-8B-Instruct": 8.03,
    "ibm-granite/granite-3.3-8b-base": 8.17,
    "ibm-granite/granite-3.3-8b-instruct": 8.17,
    "Qwen/Qwen3-8B-Base": 8.19,
    "Qwen/Qwen3-8B": 8.19,
}

# quant_failure for every player of a chained task when no upstream instruct output is usable.
UPSTREAM_FAILURE_REASON = "upstream instruct run failed"
# quant_failure for a player of an own-model quant round (OWN_R1_MODEL) whose round-1 repo is missing or not a full model.
NO_USABLE_R1_MODEL_REASON = "no usable round-1 model"

# A freeform head-to-head against the boss is a win when the challenger is under the cap with at least this fraction fewer
# effective bytes than the boss: total bytes (artifact + decoder) x the loss penalty exp(curvature x max(0, level - knee)^2),
# level being the extra loss in nats per token or the normalised loss, in the task's penalty_unit.
# Byte counts and the penalty are deterministic, so no bootstrap.
QUANT_FREEFORM_BOSS_BYTE_MARGIN = 0.03

# Fixed quant is judged by the same paired per-example test as text; freeform is decided on effective bytes, not loss.
QUANT_PAIRED_TASK_TYPES = (TaskType.QUANTFIXEDTASK,)

# A fixed head-to-head against the boss is a win when the challenger passes the paired per-example test and, on top of it,
# has a scalar loss at least this fraction better than the boss's. Any other task is a non-win banded by
# CROWN_LARGER_ALLOWANCE on the scalar loss.
QUANT_FIXED_BOSS_MIN_IMPROVEMENT = 0.01

# A quant task held on a text seed is released on the text task's own base model (the fallback) when the text boss's run
# succeeded but its output is not usable (a hub lookup can fail or lag right after the run). The fallback is final, so while
# the text tournament runs it is taken only once the seed row is trained or ready (the seed loop has seen the finished run)
# and has not changed for this long; before that the task keeps holding.
QUANT_SOURCE_FALLBACK_GRACE_SECONDS = 30 * 60

# A quant tournament can bind to a text tournament that completed within this many seconds (7 days): its seed state is final.
QUANT_SOURCE_COMPLETED_WINDOW_SECONDS = 7 * 24 * 3600

# A quant tournament that has waited this long for a text tournament to bind to raises one Discord alert (the wait is measured
# from the first time the process saw it waiting).
QUANT_SOURCE_WAIT_ALERT_SECONDS = 2 * 3600

# Analytics only (the boss-battle projection, never crowning): a lost boss task counts as lost narrowly when the challenger is
# under the cap and its effective bytes are at most this much above the boss's on freeform; on fixed there is no constant,
# the loss is narrow unless the boss would have beaten the challenger under the same paired bar with the sides swapped.
BOSS_ROUND_FREEFORM_ALLOWED_LOSS_WITHIN = 0.01

# Re-evaluations of rows whose SKU has no cached bf16 reference before the task is swapped.
QUANT_REFERENCE_EVAL_RETRIES = 1

# --- Own-model quant reference pre-pass (validator/tournament/quant_reference_prepass.py) ----------------------
# Concurrent bf16 reference measurements (one Basilica deployment each) across all (task, hotkey) pairs.
QUANT_REFERENCE_PREPASS_CONCURRENCY = 4
# Concurrent graded (Affine compression) reference measurements. Each runs for hours on 2 GPUs, so they run as their own
# background tasks, outside QUANT_REFERENCE_PREPASS_CONCURRENCY, and never hold up the other references.
QUANT_AFFINE_REFERENCE_PREPASS_CONCURRENCY = 2
# A human is pinged at every this-many-th consecutive infra failure of one (task, hotkey) measurement; it retries every
# cycle until it succeeds, and the miner's training waits for it.
QUANT_REFERENCE_PREPASS_FAILURES_BEFORE_ALERT = 3

# --- Quant registration build lint (validator/tournament/registration_lint.py) -------------------------------
# Immutable-dependency rule: hash-pinned pip, SHA-pinned git, no fetch of miner-controlled URLs.
# True excludes a violating entrant from the quant tournament; False is warn-only (violations are logged with
# their reasons and the entrant is enrolled). Enforced: general tasks run on public base models, so a build that could
# fetch anything at build time could fetch pre-computed weights.
QUANT_REGISTRATION_LINT_ENFORCE = True
# Base images a quant Dockerfile may name by tag. These namespaces belong to their publishers, so a miner cannot
# move the tag; any other image must be digest-pinned (image@sha256:...). A bare name ("python") is a Docker
# official image and always trusted.
QUANT_TRUSTED_BASE_IMAGE_PREFIXES = (
    "runpod/",
    "nvidia/",
    "nvcr.io/nvidia/",
    "pytorch/",
    "axolotlai/",
    "gradientsio/",
    "docker.io/library/",
    "library/",
)
# URL prefixes a build may curl/wget/ADD without a checksum: publisher-owned hosts no miner controls. Anything
# else needs `ADD --checksum=sha256:...` or a `sha256sum -c` in the same RUN (same build script).
QUANT_TRUSTED_FETCH_URL_PREFIXES = (
    "https://download.pytorch.org/",
    "https://developer.download.nvidia.com/",
    "https://files.pythonhosted.org/",
    "https://astral.sh/uv/",
)

# --- Compression tasks on a continuous-SFT chunk ------------------------------------------------------------------------
# A quant task whose ds names a continuous-SFT chat chunk carries that chunk's train/test files from creation; its release
# replaces them with the continuous-SFT task's prepped split of the chunk, without the calibration rows. A compression of
# the text boss's continuous model (start point DEFAULT, a shared input) trains on every row of that train file; an
# own-upstream one (OWN_UPSTREAM_MODEL) takes a tournament-seeded share of its rows (select_continuous_rows at prep): the
# QUANT_CONTINUOUS_SHARE_ROWS rows after the first QUANT_CONTINUOUS_SHARE_ROWS of that order. Neither is a continuous-SFT
# task: the ds prefix is on purpose not parsed by continuous_sft_lineage_from_ds (which would pin a seed tokenizer and size
# hours off a seed). ds is "{prefix}:{train_index}:{tournament_id}:{label}".
QUANT_CONTINUOUS_DS_PREFIX = "continuous-quant"
# The size of an own-upstream compression task's share of a chunk's train rows, and its offset in the seeded order (halves of
# the chunk if it has fewer than twice as many).
QUANT_CONTINUOUS_SHARE_ROWS = 40_000


def continuous_quant_ds(train_index: int, tournament_id: str, label: str) -> str:
    """A compression task's ds: the chunk index, the tournament that seeds the row split, and the content service label."""
    return f"{QUANT_CONTINUOUS_DS_PREFIX}:{train_index}:{tournament_id}:{label}"


def continuous_quant_train_index(ds: str | None) -> int | None:
    """Recover the chunk index from a compression task's ds, or None if ds isn't one."""
    if not ds:
        return None
    parts = ds.split(":", 2)
    if len(parts) == 3 and parts[0] == QUANT_CONTINUOUS_DS_PREFIX and parts[1].isdigit():
        return int(parts[1])
    return None


def continuous_quant_tournament(ds: str | None) -> str | None:
    """The tournament id carried in a compression task's ds, or None if ds isn't one (or carries none)."""
    if continuous_quant_train_index(ds) is None:
        return None
    parts = ds.split(":", 3)
    return parts[2] if len(parts) == 4 and parts[2] else None


def is_continuous_quant_task(task) -> bool:
    """True if a task is a quant task on a continuous-SFT chunk."""
    return task.task_type in QUANT_TASK_TYPES and continuous_quant_train_index(getattr(task, "ds", None)) is not None


def continuous_share_seed(task) -> str | None:
    """The row-split seed of a compression task that takes a share of its chunk's train rows, else None.

    The seed is "{tournament_id}:{train_index}", so the freeform and fixed tasks of one tournament get the same rows."""
    train_index, tournament_id = continuous_quant_train_index(getattr(task, "ds", None)), continuous_quant_tournament(task.ds)
    if task.task_type in QUANT_TASK_TYPES and train_index is not None and tournament_id is not None:
        if getattr(task, "training_start_point", None) == TrainingStartPoint.DEFAULT:
            # A shared-input compression of the text boss's continuous model: the text task trained on the whole chunk, so
            # the quant task takes every row.
            return None
        return f"{tournament_id}:{train_index}"
    return None


# Seed tasks: the tasks created for the boss when the first round is created (validator/tournament/seed_tasks.py).
# Model-size bands in B params for the two instruct input seeds, both inside QUANT_MODEL_SIZE_B.
SEED_INPUT_SMALL_SIZE_B = (1.0, 4.0)
SEED_INPUT_LARGE_SIZE_B = (4.0, 8.0)
# Model-size bands in B params of the text instruct seeds (TEXT_INSTRUCT_SEED_ROLES), inside QUANT_MODEL_SIZE_B. A task a
# round draws in place of a failed instruct seed role uses its role's band.
TEXT_R1_SIZE_B = (1.0, 2.0)
TEXT_R2_SIZE_B = (1.5, 4.0)
TEXT_SEED_SIZE_B: dict[SeedRole, tuple[float, float]] = {
    SeedRole.TEXT_R1: TEXT_R1_SIZE_B,
    SeedRole.TEXT_R2: TEXT_R2_SIZE_B,
    SeedRole.TEXT_R3: SEED_INPUT_LARGE_SIZE_B,
}
# Text seed roles that never share a model: a draw for one skips the model of every other live one. Models are compared by
# name without the org, case-insensitively, so one checkpoint published under two orgs is the same model.
TEXT_SEED_DISTINCT_MODEL_ROLES = frozenset({SeedRole.TEXT_R1, SeedRole.TEXT_R2})
# Pool models such a draw skips before it takes the next one anyway (a pool holding little else), with a warning.
TEXT_SEED_DISTINCT_MODEL_MAX_SKIPS = 50
# The one switch for the 7-8B case: when True the large input seed draws from the small band instead.
SEED_INPUT_LARGE_FALLS_BACK_TO_SMALL = False
# Replacements per role after a seed fails in training (the boss's row failed, a FAILURE status, a non-full-model output, an
# input seed that scored no fine-tune); one more such failure marks the row failed and halts the tournament. A prep-stage
# dataset rejection of a dataset-drawn role (PREP_TASK_FAILURE: near-duplicate or any other prep rejection) does not count:
# it redraws like prod's uncapped replacement path, bounded only by SEED_MAX_PREP_REJECTIONS.
SEED_MAX_REPLACEMENTS = 2
# Loop guard for those uncharged redraws: the Nth prep rejection of one role in one tournament marks the row failed, halts
# the tournament and alerts (20 in a row is a bug).
SEED_MAX_PREP_REJECTIONS = 20
# Task-level model-prep failures of a seed before it is given up and redrawn as a prep rejection (prep otherwise retries forever).
SEED_MAX_PREP_ATTEMPTS = 3
# A text seed holds its tournament's miner rows for at most this long, on top of the training hours of the tournament's text
# seeds (each with all of its attempts), counted from the seed's creation: the allowance for prep and for waiting on GPUs.
# Past it the seed is reported and the miners are dispatched without it.
MINER_HOLD_MARGIN_HOURS = 6

# Rounds 1-3 of a seeded text tournament are one task each, in one group. Rounds 1 and 2 play the text_r1 and text_r2
# instruct seeds: trained by the boss at tournament start and by the round's miners when the round is reached. Round 3 has
# no seed (seed_role None): it creates the GRPO task (create_affine_grpo_task) when it starts, and the boss trains it
# alongside the round's miners. A round 3 given a seed role here attaches that seed instead, and the boss round then draws
# its own GRPO task (task_creator.round_three_played_grpo); change the plan only between tournaments.
# Round 1 advances on its task; rounds 2 and 3 on average rank over every round played so far, among the remaining miners.
# Round 3 advances only one of its top TEXT_ROUND_THREE_TASK_TOP miners on the GRPO task itself (round_task_top), so a lead
# built in rounds 1 and 2 cannot carry a weak GRPO result into the boss round.
# The boss's entry is ranked in a round's standings but never takes an advancement slot.
TEXT_ROUND_THREE_TASK_TOP = 2
TEXT_ROUND_PLAN = (
    TextRoundSpec(round_number=1, seed_role=SeedRole.TEXT_R1, advance=8),
    TextRoundSpec(round_number=2, seed_role=SeedRole.TEXT_R2, advance=4),
    TextRoundSpec(round_number=3, seed_role=None, advance=1, round_task_top=TEXT_ROUND_THREE_TASK_TOP),
)

# Rounds 1-3 of an image tournament are one task each, in one group: the boss trains the task alongside the miners and is
# ranked in the round but never takes an advancement slot. Round 1 advances on its task; rounds 2 and 3 on average rank
# over every round played so far, among the remaining miners. Each round's task is one random draw from its slots: round 1
# from the round-one families (text-to-image, at most ROUND_ONE_IMAGE_MAX_SYNTH_PAIRS pairs), round 2 from
# ROUND_TWO_IMAGE_TASK_SPECS, round 3 from FINAL_ROUND_IMAGE_TASK_SPECS.
IMAGE_ROUND_PLAN = (
    ImageRoundSpec(
        round_number=1,
        task_specs=tuple((model_type, ROUND_ONE_IMAGE_TRAINING_MODE) for model_type in ROUND_ONE_IMAGE_MODEL_TYPES),
        max_num_prompts=ROUND_ONE_IMAGE_MAX_SYNTH_PAIRS,
        advance=8,
    ),
    ImageRoundSpec(round_number=2, task_specs=ROUND_TWO_IMAGE_TASK_SPECS, advance=4),
    ImageRoundSpec(round_number=3, task_specs=FINAL_ROUND_IMAGE_TASK_SPECS, advance=1),
)

# The boss round of an image tournament: this many tasks of each training mode, all created together, drawn from the
# FINAL_ROUND_IMAGE_TASK_SPECS slots other than round 3's. With the three round tasks they are the CROWN_TASKS
# head-to-heads of the crown rule.
IMAGE_BOSS_ROUND_TASKS_PER_MODE = {
    ImageTrainingMode.EDIT: 2,
    ImageTrainingMode.TEXT_TO_IMAGE: 2,
}
IMAGE_BOSS_ROUND_TASKS = sum(IMAGE_BOSS_ROUND_TASKS_PER_MODE.values())


def round_plan(
    tournament_type: TournamentType,
) -> tuple[QuantRoundSpec, ...] | tuple[TextRoundSpec, ...] | tuple[ImageRoundSpec, ...]:
    """The plan of rounds 1-3 of a tournament type that plays one: every spec has a round_number, text and image specs
    an advance count too."""
    if tournament_type == TournamentType.QUANT:
        return QUANT_ROUND_PLAN
    if tournament_type == TournamentType.TEXT:
        return TEXT_ROUND_PLAN
    if tournament_type == TournamentType.IMAGE:
        return IMAGE_ROUND_PLAN
    raise ValueError(f"No round plan for tournament type {tournament_type}")


# --- Boss round of a seeded text tournament ---------------------------------------------------------------------------
# Four tasks. Stage one: the continuous-SFT seed (attached), the text_r3 seed (attached) and the task types below (created
# with the round). Stage two: the big task (an instruct task on a 30-72B model, drawn from the BOSS_ROUND_LARGE_INSTRUCT_*
# pool), created only when the challenger can still be crowned after stage one. A tournament whose round 3 played the
# text_r3 seed draws a GRPO task in that seed's slot instead.
# FINAL_ROUND_TEXT_TASK_DISTRIBUTION and FINAL_ROUND_TEXT_TASKS above belong to the boss round of a text tournament that has
# no seeds and are left as they are.
TEXT_BOSS_ROUND_STAGE_ONE_TASK_TYPES = (TaskType.DPOTASK,)
# Stage one's tasks: the continuous task, the text_r3 slot's task and the drawn ones.
TEXT_BOSS_ROUND_STAGE_ONE_TASKS = 2 + len(TEXT_BOSS_ROUND_STAGE_ONE_TASK_TYPES)

# How long a boss round may have nothing in flight while a task still in prep keeps it from releasing the next one, before an
# alert names that task (tournament_manager._alert_if_boss_round_stalled). The alert changes nothing.
BOSS_ROUND_STALL_ALERT_SECONDS = 2 * 3600

# A boss-round task stops holding back the next task once every player's training on it is over and this long has passed
# since the last one ended: its evaluation (deployment wait included) runs on eval pods, not on the trainers, and some
# evaluations take hours (boss_round_order). It still counts as in flight for the crown and for the round's completion.
BOSS_ROUND_EVAL_RELEASE_SECONDS = 10 * 60

# Relative slack on the "at least" and "at most" crown boundaries, so that scores exactly on a decimal boundary count as
# meeting it despite floating-point rounding (a pair exactly 1% apart can compute as 0.99999999999999%).
CROWN_BOUNDARY_RELATIVE_TOLERANCE = 1e-9

# Head-to-heads of the crown rule, the same for text, image and quant: the tasks of rounds 1-3 plus the four boss-round tasks.
CROWN_TASKS = 7
# The challenger is crowned with at most this many non-wins, every non-win within the larger allowance and, with two
# non-wins, at least one of them within the smaller allowance (crown.crown_verdict).
CROWN_MAX_NON_WINS = 2
# The bands of a non-win, the same for text, fixed and freeform tasks (crown.non_win_outcome): within the smaller allowance
# when the challenger is strictly better than the boss, within the larger allowance when it is level or worse by at most
# this fraction of the boss's value, beyond both when it is worse by more.
CROWN_LARGER_ALLOWANCE = 0.01

# A text task is a win when the challenger beats the boss by at least this fraction of the boss's score magnitude (see
# challenger_beats_boss) and, on a task with per-example losses (PAIRED_BOSS_ROUND_TASK_TYPES), also passes the paired
# per-example test. Any other task is a non-win banded by CROWN_LARGER_ALLOWANCE on the score. An absolutely scored GRPO
# task is decided by the GRPO_CROWN_* rule below instead; a GRPO task scored within its batch takes this margin.
TEXT_CROWN_WIN_MARGIN = 0.01

# An absolutely scored GRPO task (crown.grpo_head_to_head; score = mean reward in [0, 1], higher is better, one point is
# 0.01) is a win when, paired prompt by prompt, the challenger's mean gap over the boss is at least GRPO_CROWN_MIN_MEAN_GAP
# and the one-sided GRPO_CROWN_BOOTSTRAP_CONFIDENCE bootstrap lower bound of that gap is above zero (thresholds.PASS_RATE_RULE;
# no dead zone, no win-rate test, a floor that does not scale with the boss's score). A non-win is beyond the allowances only
# when the boss passes the same test against the challenger. When the per-prompt results cannot be paired the task is never
# a win, and a challenger trailing by more than GRPO_CROWN_UNPAIRABLE_ALLOWANCE points of score is beyond.
# One point: the same 1% floor the other text tasks use, as an absolute gap because a pass rate has a natural scale.
GRPO_CROWN_MIN_MEAN_GAP = 0.01
# Two equal models pass at 1% by construction, so a lucky draw crowns (or, swapped, eliminates) about once in a hundred.
# With 500 prompts x 4 samples the bound clears zero only at an observed gap of about three points (estimated from a
# per-prompt gap standard deviation near 0.3, not measured), so it, not the floor, is the test that usually binds.
GRPO_CROWN_BOOTSTRAP_CONFIDENCE = 0.99
# Without pairable vectors there is no test to lean on: twice the floor keeps one noisy unpaired evaluation from ending a
# challenger's run.
GRPO_CROWN_UNPAIRABLE_ALLOWANCE = 0.02

# An image task is a win when the challenger's weighted loss is lower than the boss's by at least this fraction of the boss's
# loss (see challenger_beats_boss). The task is decided on the scalar alone, with no paired test; any other result is a non-win
# banded by CROWN_LARGER_ALLOWANCE.
IMAGE_CROWN_WIN_MARGIN = 0.01
