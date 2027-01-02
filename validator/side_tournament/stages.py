"""The stages of the Cascade tournament: the single description the driver, the pool, the task
factory and the checks read (build plan C1, with the decisions of 2027-01-01).

    round            stage            field in          GPUs per entrant   hours   cut
    round 1          IF      ('if')     every entrant     2 x H100           1       top 9 (R2_FIELD)
    round 2          maths   ('maths')  R1's top 9        2 x H100           2       top 3 (FINAL_FIELD)
    final (round 4)  code    ('code')   R2's top 3        2 x H100           4       the code winner, then the crown

(WanderingWeights, 2027-01-01 and 2027-01-02: "9 -> 3 -> 1"; the GPUs and hours are constants in
validator/tournament/gpu_requirements.py, SIDE_R1_*, SIDE_R2_* and SIDE_FINAL_*; hours are placeholders.) Round 1 has no
entrant cap: its players train in batches on the tournament GPUs; the final's 3 train at once (3 x 2 of the box's 8). The
Claude code review runs before round 2 on round 1's top 9 (driver), not before round 1. There is no round 3: the final keeps
SIDE_FINAL_ROUND_NUMBER (4), the key the lifecycle, the orchestrator and the final already use for the final task. The
boss trains in no round; the code round's winner meets its stored benchmark scores (the crown, final.py). Each miner
submits once, before round 1: one repo (script) and one answers file per stage. Each stage has its own hidden pool,
drawn after the deadline with its own seed (pool.derive_seed(secret, tournament_id, stage)) from that stage's question
set; a stage's pool holds the split its round tests on (r1, r2 or final) and, for the IF and maths stages, the held-out
splits later rounds add to their score (WanderingWeights, 2027-01-01:
"not on the actual benchmark, but from the test set", "also not in R1"): the IF pool holds gate_r2 (round 2's held-out IF
term) and gate_final (the final's), the maths pool gate_final (the final's held-out maths term). A held-out split is never a
round's test set. Each stage's question set is one file (WanderingWeights, 2027-01-02: "Just call it pool",
"have them all together"): every question in it is a candidate for the draw, and the miners' training data is the whole
file minus the week's drawn ids.

A round's score is one number (StageSpec.score_terms, the rule in score_terms.py): round 1 the mean over 750 questions, its
IF test split's R1_IF_QUESTIONS and the pooled MCQ items (MMLU-Pro and the harder source, half of them with format rules),
each counting 1; round 2 its test score plus weight x held-out IF, the final its test score plus weight x held-out IF and
weight x held-out maths; 20% of every maths and code split carries format rules (ruled_share, stage_rules.py). The cut
keeps the top of the round by that score (advance.rank), with no paired test and no extra questions. No stage keeps a
pass/fail regression check. Round 1's test split is half checkable IF questions (pool.CHECKABLE_SPLITS); an IF set
without them holds the draw.

The single-stage path (every round on the maths question set, pool splits r1/r2/r3/final/spare) is the legacy default:
its pool rows are stage 'maths' (side_pool.stage's default) and pool.draw_pool without sizes still draws it.

Every stage reads a frozen file set (stage_dataset), maths included: nothing is read from the content service's live Affine
builds.

Pure: no database, no network. Every value below that is not in the 2027-01-01 decisions is a default (marked).
"""

import importlib
import os
from dataclasses import dataclass
from dataclasses import field
from enum import Enum

from validator.side_tournament.score_terms import FINAL_TERMS
from validator.side_tournament.score_terms import R1_TERMS
from validator.side_tournament.score_terms import R2_TERMS
from validator.side_tournament.score_terms import ScoreTerm


SIDE_FINAL_ROUND_NUMBER = 4  # the final's round number (evals re-exports it)
SPARE_SPLIT = "spare"
# The held-out splits: round 2's (on the IF pool) and the final's (on the IF and maths pools). gates.py reads them.
GATE_SPLIT_R2 = "gate_r2"
GATE_SPLIT_FINAL = "gate_final"
GATE_SPLITS = (GATE_SPLIT_R2, GATE_SPLIT_FINAL)
# Every split name side_pool accepts (its CHECK). A cascade stage uses its round's split and its gate splits, and a spare
# only when SIDE_POOL_SPLITS_<STAGE> gives one (the legacy single-stage path always has one).
POOL_SPLITS = ("r1", "r2", "r3", "final", SPARE_SPLIT, *GATE_SPLITS)

# Answers files: each row is {"id", "completion"} and, optionally, the miner's own score under this key (any number, for
# any use of its script; clean.clean_answers keeps it unchanged). Answers are never graded: only rows on a pool question,
# bad rows and rows the smuggling scan flags are dropped.
ANSWER_ROW_SCORE_KEY = "score"

# The IF question set's id key: build_if_dataset writes extra.id.
IF_QUESTION_ID_KEY_DEFAULT = "id"
QUESTION_ID_KEY_ENV = "SIDE_QUESTION_ID_KEY_{stage}"  # e.g. SIDE_QUESTION_ID_KEY_IF=prompt_id
POOL_SPLITS_ENV = "SIDE_POOL_SPLITS_{stage}"  # e.g. SIDE_POOL_SPLITS_CODE="final=300" (",spare=200" adds a reserve)

# Gate eval sets are stored under round_number GATE_KEY_BASE * round + benchmark index (C7). They do not collide with the
# scan (0) or a round (1..4).
GATE_KEY_BASE = 1000
MAX_GATE_BENCHMARKS = 99
# The benchmark index (gates.GATE_BENCHMARK_INDEX) of each stage's held-out gate ("heldout:<stage>"), kept here so
# stage_of_eval_key can name the stage (and so the question id key) of a held-out gate set. 0..4 are the public benchmarks.
HELDOUT_GATE_INDEX = {"if": 5, "maths": 6}

# Where a "stage_manifest" stage's frozen file set lives: <prefix>manifest.json plus the files it lists, in the bucket
# SIDE_DATASET_BUCKET (default: the validator's S3_BUCKET_NAME). Every value can be set per stage by env.
DATASET_KEY_PREFIX_DEFAULT = "side/datasets/{stage}/{version}/"
# The content-service bucket's public base url: <base>/<key> is any stage file (ops/tools/side_tournament/
# recompute_pool_draw.py --base-url reads the pinned sets from it; by default it reads them from the public API's
# GET /cascade/stage-files once the tournament is completed). Everything on the content service is public (WanderingWeights,
# 2027-01-01); only a pool's seed is secret until its tournament is completed.
PUBLIC_DATASET_BASE_URL = "https://s3.eu-central-003.backblazeb2.com/gradients-validator"
DATASET_MANIFEST_NAME = "manifest.json"
DATASET_BUCKET_ENV = "SIDE_DATASET_BUCKET"
DATASET_VERSION_ENV = "SIDE_DATASET_VERSION_{stage}"  # e.g. SIDE_DATASET_VERSION_IF=2027-01-01
DATASET_MANIFEST_SHA256_ENV = "SIDE_DATASET_MANIFEST_SHA256_{stage}"
DATASET_KEY_PREFIX_ENV = "SIDE_DATASET_PREFIX_{stage}"  # e.g. SIDE_DATASET_PREFIX_CODE=side/datasets/code/v1/
# A stage's pool audit (code: audit_code_dataset.py's cheatable.json, pool.audit_excluded_ids), in the same prefix and
# pinned by its own sha256. Not served by GET /cascade/questions; GET /cascade/stage-files serves it once the tournament
# is completed, and recompute_pool_draw reads it like the stage's other files.
DATASET_POOL_AUDIT_FILE_ENV = "SIDE_DATASET_POOL_AUDIT_FILE_{stage}"
DATASET_POOL_AUDIT_SHA256_ENV = "SIDE_DATASET_POOL_AUDIT_SHA256_{stage}"

ROUND_QUESTIONS = 500  # decision 2027-01-01: 500 questions per round and in the final
# The field of each round after round 1 (WanderingWeights, 2027-01-02: "9 -> 3 -> 1"): round 1's top 9 play round 2
# (reviewed first, a caught one replaced by the next from round 1); round 2's top 3 play the code round (3 x 2 H100 at
# once on one 8x box, gpu_requirements.SIDE_FINAL_*).
R2_FIELD = 9
FINAL_FIELD = 3
# WanderingWeights, 2027-01-02: round 1's IF test is 300 questions (150 checkable, 150 plain), beside its 450 MCQ items.
R1_IF_QUESTIONS = 300
# TODO(pin): the gold-filtered checkable IF pool (build_checkable_if.py, work folder checkable_if_out_v3: 57,932 questions,
# 6,014 checkable) waits for its solver pass; then upload it and set STAGES[Stage.IF]'s dataset_version,
# dataset_manifest_sha256 (and the docs' row count) to it. Until then the IF pin below has no checkable question and the
# IF draw holds (pool.CheckableDrawError, the pool-hold alert); it never draws round 1 plain.
CHECKABLE_IF_POOL_PENDING = "checkable_if_out_v3"
FINAL_GATE_QUESTIONS = 500  # WanderingWeights, 2027-01-02: the maths pool's held-out gate_final split, up from 300
# Section 12 (WanderingWeights, 2027-01-02: "yep thats fine"): the IF pool's two held-out splits, 200 plain IF questions
# each (pool.py draws them from the plain rows only). SIDE_POOL_SPLITS_IF overrides them like any split.
IF_GATE_R2_QUESTIONS = 200
IF_FINAL_GATE_QUESTIONS = 200
# Section 12 (WanderingWeights, 2027-01-02: "keep it at 100"): the share of every maths and code split whose questions
# carry format rules (stage_rules.py), 100 of 500; a right answer with a rule broken scores 0.5.
MATHS_RULED_SHARE = 0.2
CODE_RULED_SHARE = 0.2


class Stage(str, Enum):
    IF = "if"
    MATHS = "maths"
    CODE = "code"


STAGE_NAMES = tuple(stage.value for stage in Stage)
DEFAULT_STAGE = Stage.MATHS  # the legacy single-stage path, and side_pool.stage's column default


class UnknownStageError(ValueError):
    pass


@dataclass(frozen=True)
class StageSpec:
    stage: Stage
    round_number: int
    split: str  # the pool split the round tests on
    # the stage pool in draw order: the round's split, then its held-out gate splits (if any)
    split_sizes: dict[str, int]
    question_id_key: str  # the key of the question id in a row's extra JSON
    dataset_source: str  # "stage_manifest": a frozen stage file set (stage_dataset), the only source
    reward_function: str  # "module:factory" of the stage's reward function factory (C4, C5, C6)
    keep_after: int | None  # field left after the round's cut; None: the final (the code round's winner, then the crown)
    # The round's additive score terms (score_terms.py, WanderingWeights, 2027-01-02): R1 the MCQ term; R2 the held-out IF
    # split; the final the held-out IF split and the held-out maths split (the maths pool's gate_final, graded by the maths
    # stage's reward function; never the public maths benchmark, a crown benchmark only). Never the stage's own skill,
    # except on purpose round 1's MCQ term: its ruled half tests rule following on answers that are checked.
    score_terms: tuple[ScoreTerm, ...] = field(default=())
    # The final only: the crown benchmarks the finalist then runs against the boss's stored scores (gates.crown_rule; the
    # boss's vector on each is its first measurement, gates.run_round_gates with a boss reference). gates.boss_benchmarks
    # adds tb2 when enabled (the 7th, IFBench, is decided and listed here).
    boss_benchmarks: tuple[str, ...] = field(default=())
    dataset_version: str | None = None  # the frozen stage file set's version (side_pool.source_ref); None until built
    # A "stage_manifest" stage's file set (stage_dataset): its manifest.json's sha256 pins every file (the manifest holds
    # each file's sha256); the stage's one questions file by name: the draw's candidates, and minus the week's drawn ids
    # the train file (IF and maths: pool.jsonl; code: questions.jsonl).
    dataset_manifest_sha256: str | None = None
    dataset_questions_file: str | None = None
    # The stage's pool audit file in its file set and that file's sha256 (None: no audit, nothing excluded from the draw).
    # A stage with one pinned never draws without it (stage_data.pool_audit_exclusions).
    dataset_pool_audit_file: str | None = None
    dataset_pool_audit_sha256: str | None = None
    # The round task's GRPO columns beyond prompt and extra (maths: the Affine build's rollouts and SFT traces; None: none),
    # and its system prompt as "module:NAME" (None: no system prompt; IF and code carry their instructions in the prompt).
    rollouts_column: str | None = None
    sft_column: str | None = None
    system_prompt: str | None = None
    # The share of each of the stage's splits whose questions carry format rules (stage_rules.py: attached when a split's
    # test records are cut, graded by the stage's reward_function); 0.0: none.
    ruled_share: float = 0.0

    @property
    def is_final(self) -> bool:
        return self.round_number == SIDE_FINAL_ROUND_NUMBER

    @property
    def pool_size(self) -> int:
        return sum(self.split_sizes.values())


STAGES: dict[Stage, StageSpec] = {
    Stage.IF: StageSpec(
        stage=Stage.IF,
        round_number=1,
        split="r1",
        # WanderingWeights, 2027-01-01: the IF pool also holds R2's and the final's held-out gates
        split_sizes={
            "r1": R1_IF_QUESTIONS,
            GATE_SPLIT_R2: IF_GATE_R2_QUESTIONS,
            GATE_SPLIT_FINAL: IF_FINAL_GATE_QUESTIONS,
        },
        question_id_key=IF_QUESTION_ID_KEY_DEFAULT,
        dataset_source="stage_manifest",
        # answer_rules: plain IF rows graded exactly as if_constraints_reward, checkable rows with their answer (decision
        # 2027-01-02)
        reward_function="validator.tasks.rewards.answer_rules:answer_rules_reward_function",
        keep_after=R2_FIELD,
        score_terms=R1_TERMS,  # WanderingWeights, 2027-01-02: R1's 450 MCQ items, pooled with the 300 IF questions
        # TODO(pin) CHECKABLE_IF_POOL_PENDING: this set has no checkable question, so its draw holds.
        # The IF set built by build_if_dataset.py (58,091 questions), its train.jsonl and test.jsonl of 2027-01-01 merged
        # into one pool.jsonl by merge_stage_pool.py, in side/datasets/if/2027-01-02/.
        dataset_version="2027-01-02",
        # Also on HF (private): gradients-io-tournaments/aa-side-if-pool-2027-01-02@605a49ab.
        dataset_manifest_sha256="2cdd1eecd1c7dc1659357f2704994876a7a91b269bc475b79b1d6d03643ec30a",
        dataset_questions_file="pool.jsonl",
    ),
    Stage.MATHS: StageSpec(
        stage=Stage.MATHS,
        round_number=2,
        split="r2",
        # WanderingWeights, 2027-01-01: the maths pool also holds the final's held-out gate
        split_sizes={"r2": ROUND_QUESTIONS, GATE_SPLIT_FINAL: FINAL_GATE_QUESTIONS},
        question_id_key="task_id",  # the Affine build's extra.task_id
        dataset_source="stage_manifest",
        # math_rules_reward: every question graded by math_boxed_answer_reward unchanged, the ruled share with its rules
        # on top (section 12)
        reward_function="validator.tasks.rewards.stage_rules:math_rules_reward_function",
        keep_after=FINAL_FIELD,
        # WanderingWeights, 2027-01-02: R2 adds the R1 (IF) skill only, on the IF pool's held-out gate_r2 split
        score_terms=R2_TERMS,
        # A frozen copy of the content service's Affine GRPO build 8 (train 8,627 rows with rollouts and SFT traces, test
        # 5,920 eligible questions, WanderingWeights, 2027-01-01: "we can't rely on affine keeping that data public"),
        # merged into one pool.jsonl by merge_stage_pool.py (test rows first, then train), in side/datasets/maths/2027-01-02/.
        # The task keeps the build's rollouts and SFT columns (empty on the former test rows) and Affine's system prompt.
        dataset_version="2027-01-02",
        # Also on HF (private): gradients-io-tournaments/aa-side-maths-pool-2027-01-02@e31eb42c.
        dataset_manifest_sha256="cbd58f58c15637dd034c00bd656c6725cd2da70ca18bd2cea20b1dec5776ba83",
        dataset_questions_file="pool.jsonl",
        rollouts_column="rollouts",
        sft_column="sft",
        system_prompt="validator.tasks.synthetics.constants:AFFINE_GRPO_SYSTEM_PROMPT",
        ruled_share=MATHS_RULED_SHARE,
    ),
    Stage.CODE: StageSpec(
        stage=Stage.CODE,
        round_number=SIDE_FINAL_ROUND_NUMBER,
        split="final",
        # SIDE_POOL_SPLITS_CODE fits it to the built set
        split_sizes={"final": ROUND_QUESTIONS},
        question_id_key="task_id",  # build_code_dataset.question_row writes extra.task_id (and the same value as id)
        dataset_source="stage_manifest",
        # code_rules_reward: every question graded by code_tests_reward unchanged (the sandboxed tests), the ruled share with
        # its rules on top (section 12)
        reward_function="validator.tasks.rewards.stage_rules:code_rules_reward_function",
        keep_after=None,
        # WanderingWeights, 2027-01-02: the held-out IF (IF pool gate_final) and held-out maths (maths pool gate_final)
        # terms; then the crown against the boss's stored scores: IFEval, maths, BeyondAIME, LCB, MMLU-Pro, IFBench (the
        # 7th, decided 2027-01-02) (+ TB2 when enabled).
        score_terms=FINAL_TERMS,
        boss_benchmarks=("ifeval", "maths", "beyond_aime", "lcb", "mmlu_pro", "ifbench"),
        # The code set built by build_code_dataset.py --verify --cross-exec (9,369 questions), in side/datasets/code/2027-01-01/.
        dataset_version="2027-01-01",
        dataset_manifest_sha256="f0a37d835b4a279382d4588a225008fc5682618d54b7019c428b66dff5cff726",
        dataset_questions_file="questions.jsonl",  # the train file is it minus the pool, the test set its pool rows
        # audit_code_dataset.py's audit of that questions file (questions_sha256 c7e8cbf6..., reward 1/code-tests): 6,345
        # pool exclusions (18 cheatable plus every question of a near-duplicate cluster of two or more), 3,024 drawable
        dataset_pool_audit_file="cheatable.json",
        dataset_pool_audit_sha256="ace3ddff0116422b73dff7b36570c0b73372e51af14bfe6a4a89e696e6f61d42",
        ruled_share=CODE_RULED_SHARE,
    ),
}

CASCADE: tuple[StageSpec, ...] = tuple(sorted(STAGES.values(), key=lambda item: item.round_number))
CASCADE_ROUND_NUMBERS: tuple[int, ...] = tuple(item.round_number for item in CASCADE)  # (1, 2, 4)


def as_stage(stage: Stage | str) -> Stage:
    try:
        return Stage(stage.value if isinstance(stage, Stage) else str(stage).strip().lower())
    except ValueError:
        raise UnknownStageError(f"Unknown side tournament stage {stage!r}; stages are {STAGE_NAMES}") from None


def spec(stage: Stage | str) -> StageSpec:
    return STAGES[as_stage(stage)]


def stage_of_round(round_number: int) -> Stage:
    """The cascade stage a round plays (1 -> if, 2 -> maths, 4 -> code). Raises for a round the cascade does not play (3)."""
    for item in CASCADE:
        if item.round_number == round_number:
            return item.stage
    raise UnknownStageError(f"The cascade plays rounds {CASCADE_ROUND_NUMBERS}, not {round_number}")


def round_split_name(round_number: int) -> str:
    """The pool split a round tests on: r<n>, the final's 'final' (legacy and cascade alike). Not checked against
    POOL_SPLITS (round_test_set.round_split is)."""
    return "final" if round_number == SIDE_FINAL_ROUND_NUMBER else f"r{round_number}"


def gate_split_name(round_number: int) -> str:
    """The held-out split a round's term reads (in the earlier stages' pools): round 2 gate_r2, the final gate_final.
    Raises UnknownStageError for a round with no held-out split (round 1: its term is the MCQ term only)."""
    if round_number == 2:
        return GATE_SPLIT_R2
    if round_number == SIDE_FINAL_ROUND_NUMBER:
        return GATE_SPLIT_FINAL
    raise UnknownStageError(f"Round {round_number} has no held-out gate split")


def next_stage(stage: Stage | str) -> Stage | None:
    """The stage after this one in the cascade; None after the final."""
    index = CASCADE.index(spec(stage))
    return CASCADE[index + 1].stage if index + 1 < len(CASCADE) else None


def _env_name(template: str, stage: Stage) -> str:
    return template.format(stage=stage.value.upper())


def question_id_key(stage: Stage | str | None = None) -> str:
    """The extra-JSON key of a stage's question id; env SIDE_QUESTION_ID_KEY_<STAGE> overrides it. None: legacy maths."""
    item = spec(stage if stage is not None else DEFAULT_STAGE)
    return os.getenv(_env_name(QUESTION_ID_KEY_ENV, item.stage), "").strip() or item.question_id_key


def parse_split_sizes(text: str) -> dict[str, int]:
    """'final=300,spare=200' -> {'final': 300, 'spare': 200}. Raises ValueError on a malformed entry or unknown split."""
    sizes: dict[str, int] = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, sep, value = part.partition("=")
        name = name.strip()
        if not sep or name not in POOL_SPLITS or name in sizes:
            raise ValueError(f"Bad pool split entry {part!r} (splits: {POOL_SPLITS}, each once)")
        sizes[name] = int(value)
        if sizes[name] < 0:
            raise ValueError(f"Pool split {name} has a negative size")
    return sizes


def stage_split_sizes(stage: Stage | str) -> dict[str, int]:
    """The stage pool's split sizes in draw order (the round's split, the stage's gate splits); env
    SIDE_POOL_SPLITS_<STAGE> overrides the defaults and may add a spare split (a reserve no cut reads, kept out of the
    train file; none by default). A held-out split it leaves out keeps its default (a split of 0 gives its term 0).
    Raises ValueError when the override gives the round's split no question or names a split the stage's pool does not
    have."""
    item = spec(stage)
    override = os.getenv(_env_name(POOL_SPLITS_ENV, item.stage), "").strip()
    if not override:
        return dict(item.split_sizes)
    sizes = parse_split_sizes(override)
    allowed = set(item.split_sizes) | {SPARE_SPLIT}
    if sizes.get(item.split, 0) <= 0 or set(sizes) - allowed:
        raise ValueError(f"{_env_name(POOL_SPLITS_ENV, item.stage)}={override!r}: needs {item.split}>0 and only {allowed}")
    out = {item.split: sizes[item.split]}
    if SPARE_SPLIT in sizes:
        out[SPARE_SPLIT] = sizes[SPARE_SPLIT]
    for name, default in item.split_sizes.items():
        if name in GATE_SPLITS:
            out[name] = sizes.get(name, default)
    return out


def stage_holding_split(rows: list[dict], split: str) -> str:
    """The one stage of a tournament's pool rows (dicts with split, and stage: missing means the legacy 'maths') that holds
    the split. Raises ValueError when no stage or more than one does."""
    holders = {row.get("stage") or DEFAULT_STAGE.value for row in rows if row["split"] == split}
    if len(holders) != 1:
        raise ValueError(f"The side pool's {split} split is held by stages {sorted(holders)}, not exactly one")
    return holders.pop()


def gate_eval_key(round_number: int, benchmark_index: int) -> int:
    """The side_eval_sets / side_evals round_number of a round's gate set number benchmark_index (0-based)."""
    if round_number not in CASCADE_ROUND_NUMBERS:
        raise UnknownStageError(f"Round {round_number} is not a cascade round {CASCADE_ROUND_NUMBERS}")
    if not 0 <= benchmark_index < MAX_GATE_BENCHMARKS:
        raise ValueError(f"Gate benchmark index {benchmark_index} is not in 0..{MAX_GATE_BENCHMARKS - 1}")
    return GATE_KEY_BASE * round_number + benchmark_index


def stage_of_eval_key(key: int) -> Stage | None:
    """The stage whose questions an eval set key holds: a round (1, 2, 4) or a held-out gate set (gate_eval_key(round,
    HELDOUT_GATE_INDEX[stage]): a slice of that stage's pool). None for any other key (the scan's 0, a public benchmark's
    gate set: its questions are a benchmark's, not a stage's)."""
    if key >= GATE_KEY_BASE:
        index = key % GATE_KEY_BASE
        held = [name for name, value in HELDOUT_GATE_INDEX.items() if value == index]
        return as_stage(held[0]) if held and key // GATE_KEY_BASE in CASCADE_ROUND_NUMBERS else None
    try:
        return stage_of_round(key)
    except UnknownStageError:
        return None


class StageDatasetNotConfigured(NotImplementedError):
    """A stage's frozen file set has no version or manifest sha256 yet: its pool and tasks hold with this reason."""


@dataclass(frozen=True)
class StageDataset:
    """Where a "stage_manifest" stage's file set is: bucket keys of its manifest and of its one questions file."""

    stage: Stage
    version: str
    prefix: str
    manifest_sha256: str
    questions_file: str
    pool_audit_file: str | None = None
    pool_audit_sha256: str | None = None

    @property
    def manifest_key(self) -> str:
        return self.prefix + DATASET_MANIFEST_NAME

    @property
    def pool_audit_key(self) -> str | None:
        return self.prefix + self.pool_audit_file if self.pool_audit_file else None

    @property
    def source_ref(self) -> str:
        """What side_pool.source_ref and the task's ds record: the stage and its file set's version."""
        return f"side-{self.stage.value}:{self.version}"


def stage_dataset(stage: Stage | str) -> StageDataset:
    """A "stage_manifest" stage's file set from stages.STAGES, each value overridable by env (SIDE_DATASET_VERSION_<STAGE>,
    SIDE_DATASET_MANIFEST_SHA256_<STAGE>, SIDE_DATASET_PREFIX_<STAGE>, SIDE_DATASET_POOL_AUDIT_FILE_<STAGE>,
    SIDE_DATASET_POOL_AUDIT_SHA256_<STAGE>). Raises StageDatasetNotConfigured without a version
    or manifest sha256, ValueError for a stage whose questions come from elsewhere."""
    item = spec(stage)
    if item.dataset_source != "stage_manifest":
        raise ValueError(f"The {item.stage.value} stage's questions come from {item.dataset_source}, not a stage file set")
    version = os.getenv(_env_name(DATASET_VERSION_ENV, item.stage), "").strip() or item.dataset_version
    sha256 = os.getenv(_env_name(DATASET_MANIFEST_SHA256_ENV, item.stage), "").strip() or item.dataset_manifest_sha256
    if not version or not sha256:
        raise StageDatasetNotConfigured(
            f"The {item.stage.value} stage's question set is not configured: set its dataset_version and manifest sha256 "
            f"(stages.py, or {_env_name(DATASET_VERSION_ENV, item.stage)} and "
            f"{_env_name(DATASET_MANIFEST_SHA256_ENV, item.stage)})"
        )
    prefix = os.getenv(_env_name(DATASET_KEY_PREFIX_ENV, item.stage), "").strip() or DATASET_KEY_PREFIX_DEFAULT.format(
        stage=item.stage.value, version=version
    )
    if not prefix.endswith("/"):
        prefix += "/"
    audit_file = os.getenv(_env_name(DATASET_POOL_AUDIT_FILE_ENV, item.stage), "").strip() or item.dataset_pool_audit_file
    audit_sha256 = os.getenv(_env_name(DATASET_POOL_AUDIT_SHA256_ENV, item.stage), "").strip() or item.dataset_pool_audit_sha256
    if bool(audit_file) != bool(audit_sha256):
        raise StageDatasetNotConfigured(
            f"The {item.stage.value} stage's pool audit needs both a file and a sha256 "
            f"({_env_name(DATASET_POOL_AUDIT_FILE_ENV, item.stage)}, {_env_name(DATASET_POOL_AUDIT_SHA256_ENV, item.stage)})"
        )
    return StageDataset(
        stage=item.stage,
        version=version,
        prefix=prefix,
        manifest_sha256=sha256.lower(),
        questions_file=item.dataset_questions_file,
        pool_audit_file=audit_file or None,
        pool_audit_sha256=audit_sha256.lower() if audit_sha256 else None,
    )


def _resolve(ref: str):
    module, _, name = ref.partition(":")
    return getattr(importlib.import_module(module), name)


def reward_function_factory(stage: Stage | str):
    """The stage's reward function factory, imported on call."""
    return _resolve(spec(stage).reward_function)


def system_prompt(stage: Stage | str) -> str | None:
    """The stage's round task system prompt (imported on call), or None."""
    ref = spec(stage).system_prompt
    return _resolve(ref) if ref else None
