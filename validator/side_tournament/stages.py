"""The stages of the affine answers side tournament cascade: the single description the driver, the pool, the task
factory and the checks read (build plan C1, with the decisions of 2027-01-01).

    round 1                IF      ('if')     cut 8 -> 4
    round 2                maths   ('maths')  cut 4 -> 1
    final (round 4)        code    ('code')   the challenger against the boss, trained longer

There is no round 3: the final keeps SIDE_FINAL_ROUND_NUMBER (4), the key the lifecycle, the orchestrator and the final
already use for the final task. The boss plays every round as an entrant. Each miner submits once, before round 1: one
repo (script) and one answers file per stage. Each stage has its own hidden pool, drawn after the deadline with its own
seed (pool.derive_seed(secret, tournament_id, stage)) from that stage's question set; a stage's pool holds the split its
round tests on (r1, r2 or final) and a spare split for the top-ups of an undecided cut.

The single-stage path (every round on the Affine maths build, pool splits r1/r2/r3/final/spare) is the legacy default:
its pool rows are stage 'maths' (side_pool.stage's default) and pool.draw_pool without sizes still draws it.

Pure: no database, no network. Every value below that is not in the 2027-01-01 decisions is a default (marked).
"""

import importlib
import os
from dataclasses import dataclass
from dataclasses import field
from enum import Enum


SIDE_FINAL_ROUND_NUMBER = 4  # the final's round number (evals re-exports it)
SPARE_SPLIT = "spare"
# Every split name side_pool accepts (its CHECK). A cascade stage uses its round's split and spare only.
POOL_SPLITS = ("r1", "r2", "r3", "final", SPARE_SPLIT)

# Answers files: each row is {"id", "completion"}; clean adds a per-row grader score under this key. A wrong answer is
# never dropped (it stays, scored); only rows on a pool question and rows the smuggling scan flags are dropped.
ANSWER_ROW_SCORE_KEY = "score"

# Default while the IF question set has not fixed its id key (not decided on 2027-01-01).
IF_QUESTION_ID_KEY_DEFAULT = "id"
QUESTION_ID_KEY_ENV = "SIDE_QUESTION_ID_KEY_{stage}"  # e.g. SIDE_QUESTION_ID_KEY_IF=prompt_id
POOL_SPLITS_ENV = "SIDE_POOL_SPLITS_{stage}"  # e.g. SIDE_POOL_SPLITS_CODE="final=300,spare=200"

# Gate eval sets are stored under round_number GATE_KEY_BASE * round + benchmark index (C7). They do not collide with the
# scan (0), a round (1..4) or its extensions (round * 100 + 1..99, extensions.extension_key).
GATE_KEY_BASE = 1000
MAX_GATE_BENCHMARKS = 99

ROUND_QUESTIONS = 500  # decision 2027-01-01: 500 questions per round and in the final
TOP_UP_QUESTIONS = 500  # one top-up of an undecided cut (extensions.EXTENSION_QUESTIONS)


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
    split_sizes: dict[str, int]  # the stage pool: the round's split, then the spare split (top-ups), in draw order
    question_id_key: str  # the key of the question id in a row's extra JSON
    dataset_source: str  # "affine_build": the pinned content-service build; "stage_manifest": a frozen stage file set
    reward_function: str  # "module:factory" of the stage's reward function factory (C4, C5, C6)
    keep_after: int | None  # field left after the round's cut; None: the final (one verdict against the boss)
    gate_benchmarks: tuple[str, ...] = field(default=())  # default (C7): the other stages' benchmarks
    dataset_version: str | None = None  # the frozen stage file set's version (side_pool.source_ref); None until built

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
        split_sizes={"r1": ROUND_QUESTIONS, SPARE_SPLIT: 3 * TOP_UP_QUESTIONS},  # default: three top-ups
        question_id_key=IF_QUESTION_ID_KEY_DEFAULT,
        dataset_source="stage_manifest",
        reward_function="validator.tasks.rewards.if_checks:if_constraints_reward_function",  # C4, not built yet
        keep_after=4,
        gate_benchmarks=("maths", "lcb"),
    ),
    Stage.MATHS: StageSpec(
        stage=Stage.MATHS,
        round_number=2,
        split="r2",
        split_sizes={"r2": ROUND_QUESTIONS, SPARE_SPLIT: 3 * TOP_UP_QUESTIONS},  # default: three top-ups
        question_id_key="task_id",  # the Affine build's extra.task_id
        dataset_source="affine_build",
        reward_function="validator.tasks.rewards.math_answer:math_answer_reward_function",
        keep_after=1,
        gate_benchmarks=("ifeval", "lcb"),
    ),
    Stage.CODE: StageSpec(
        stage=Stage.CODE,
        round_number=SIDE_FINAL_ROUND_NUMBER,
        split="final",
        # default: the code set is small (a 1,200-row sample gave 414 problems), so one top-up; SIDE_POOL_SPLITS_CODE
        # fits it to the built set
        split_sizes={"final": ROUND_QUESTIONS, SPARE_SPLIT: TOP_UP_QUESTIONS},
        question_id_key="task_id",  # build_code_dataset.question_row writes extra.task_id (and the same value as id)
        dataset_source="stage_manifest",
        reward_function="validator.tasks.rewards.code_tests:code_tests_reward_function",
        keep_after=None,
        gate_benchmarks=("ifeval", "maths"),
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
    """The stage pool's split sizes, the round's split first; env SIDE_POOL_SPLITS_<STAGE> overrides the defaults.
    Raises ValueError when the override gives the round's split no question or names any split but it and spare."""
    item = spec(stage)
    override = os.getenv(_env_name(POOL_SPLITS_ENV, item.stage), "").strip()
    if not override:
        return dict(item.split_sizes)
    sizes = parse_split_sizes(override)
    allowed = {item.split, SPARE_SPLIT}
    if sizes.get(item.split, 0) <= 0 or set(sizes) - allowed:
        raise ValueError(f"{_env_name(POOL_SPLITS_ENV, item.stage)}={override!r}: needs {item.split}>0 and only {allowed}")
    return {item.split: sizes[item.split], SPARE_SPLIT: sizes.get(SPARE_SPLIT, 0)}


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


def reward_function_factory(stage: Stage | str):
    """The stage's reward function factory, imported on call. Raises ImportError while it is not built (IF: C4)."""
    module, _, name = spec(stage).reward_function.partition(":")
    return getattr(importlib.import_module(module), name)
