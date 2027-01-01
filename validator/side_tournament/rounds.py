"""Round tasks of the affine answers side tournament cascade: one GRPO task per round, every player on it.

The cascade (stages.py): round 1 IF, round 2 maths, the final (round 4) code. A round task is its stage's GRPO task with
training_start_point OWN_PREVIOUS_ROUND:

- maths: the Affine GRPO task (create_affine_grpo_task) on the pool's pinned build; IF and code: the stage task factory
  (scheduler.create_side_stage_task on the stage's frozen file set; NotImplementedError while the set has no version);
- its test set is the round's pool split of its stage (r1, r2, final) and its train file drops every pool question of
  that stage (prep: round_test_set.side_round_split);
- it has no model prep (lifecycle.tasks.task_needs_model_prep);
- relay: every player, the boss included, starts from the same start model, start_model_repo (the previous round's
  winner, or the round's start model carried forward; side_round_results). It is set on each player's task node
  (task_nodes.starting_model_repo) when it is not the task's own model, and must be full weights (D10);
- adapters are refused at evaluation (single_grpo_absolute: GrpoGenerationJob.require_full_weights).

Order of writes: task, round row, players (node, expected repo, starting model), then the tournament task row last. Prep
of a round task is held until that last row exists (preparation._side_round_pool), so no player is dispatched before its
starting model is set, and no task is prepped on a random test set.

Nothing here schedules rounds: the side tournament driver calls create_side_round_task (the final: final.run_final_step).
"""

from dataclasses import dataclass
from dataclasses import field

from huggingface_hub.errors import RepositoryNotFoundError

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tasks as task_sql
import validator.db.sql.tournaments as tournament_sql
from core.constants.credentials import RAYONLABS_HF_USERNAME
from core.constants.environments import TrainingStartPoint
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.db.database import PSQLDB
from validator.db.sql.affine_grpo import get_affine_grpo_task_build
from validator.db.sql.nodes import get_node_by_hotkey
from validator.side_tournament import stages
from validator.side_tournament.round_test_set import round_split
from validator.tasks.models import RawTask
from validator.tasks.quant_input_repo import full_model_rejection
from validator.tasks.synthetics.scheduler import create_affine_grpo_task
from validator.tournament.constants import AFFINE_GRPO_MODEL_ID
from validator.tournament.models import Group
from validator.tournament.models import GroupRound
from validator.tournament.models import RoundType
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentTask
from validator.tournament.models import generate_round_id


logger = get_logger(__name__)

SIDE_ROUND_HOURS = 2.0  # read at call time (the test harness patches it)
SIDE_ROUND_NUMBERS = stages.CASCADE_ROUND_NUMBERS  # (1, 2, 4): the final is round SIDE_FINAL_ROUND_NUMBER, no round 3
BASE_START_MODEL = AFFINE_GRPO_MODEL_ID  # round 1's start model: the task's own model


class SideRoundError(RuntimeError):
    """The round task cannot be created as asked; nothing of it is left behind except the round row."""


@dataclass
class SideRoundTask:
    round_id: str
    task: RawTask
    # hotkey -> the starting model it trains from (None: the task's own model).
    players: dict[str, str | None] = field(default_factory=dict)
    # hotkey -> why it is not on the task.
    left_out: dict[str, str] = field(default_factory=dict)


def side_round_group_id(round_id: str) -> str:
    return f"{round_id}_group_001"


def side_round_expected_repo_name(tournament_id: str, task_id: str, hotkey: str) -> str:
    """The repo the trainer uploads a player's output to, as on every tournament task."""
    return f"tournament-{tournament_id}-{task_id}-{hotkey[:8]}"


async def _round_task_id(tournament_id: str, round_number: int, psql_db: PSQLDB) -> str | None:
    tasks = await tournament_sql.get_tournament_tasks(generate_round_id(tournament_id, round_number), psql_db)
    if len(tasks) > 1:
        raise SideRoundError(f"Side round {round_number} of {tournament_id} has {len(tasks)} tasks, not one")
    return tasks[0].task_id if tasks else None


async def previous_round_output(tournament_id: str, round_number: int, hotkey: str, psql_db: PSQLDB) -> tuple[str | None, str]:
    """(repo, reason): the player's full-weights output of round round_number - 1 in the tournament namespace, or None with
    why not. A hub error other than a missing repo raises (try again later, not the player's fault). The cascade's relay
    does not use it for players (everyone starts from the round's start model); kept for the legacy single-stage path."""
    previous_task_id = await _round_task_id(tournament_id, round_number - 1, psql_db)
    if previous_task_id is None:
        raise SideRoundError(f"Side round {round_number - 1} of {tournament_id} has no task")
    repo_name = await task_sql.get_expected_repo_name(previous_task_id, hotkey, psql_db)
    if not repo_name:
        return None, f"not on the round {round_number - 1} task"
    repo = f"{RAYONLABS_HF_USERNAME}/{repo_name}"
    try:
        rejection = await full_model_rejection(repo)
    except RepositoryNotFoundError:
        return None, f"no round {round_number - 1} output ({repo} does not exist)"
    if rejection is not None:
        return None, f"round {round_number - 1} output {repo} is not full weights: {rejection}"
    return repo, ""


async def _ensure_round_row(tournament_id: str, round_number: int, psql_db: PSQLDB) -> str:
    round_id = generate_round_id(tournament_id, round_number)
    rounds = await tournament_sql.get_tournament_rounds(tournament_id, psql_db)
    if not any(existing.round_id == round_id for existing in rounds):
        await tournament_sql.insert_tournament_round(
            TournamentRoundData(
                round_id=round_id, tournament_id=tournament_id, round_number=round_number, round_type=RoundType.GROUP
            ),
            psql_db,
        )
    return round_id


async def _ensure_group_row(round_id: str, hotkeys: list[str], psql_db: PSQLDB) -> str:
    """The round's one group (tournament_tasks.group_id references tournament_groups), with the players as members."""
    group_id = side_round_group_id(round_id)
    if not any(group.group_id == group_id for group in await tournament_sql.get_tournament_groups(round_id, psql_db)):
        await tournament_sql.insert_tournament_groups_with_members(
            round_id, GroupRound(round_id=round_id, groups=[Group(member_ids=hotkeys)]), psql_db
        )
    return group_id


async def create_stage_task(
    config: Config, stage: stages.Stage, hours: float, pinned_build_id: int | None, source_ref: str | None = None
) -> RawTask:
    """The stage's GRPO task (scheduler.create_side_stage_task): maths is the Affine GRPO task on the pinned build; IF and
    code a task on the stage's frozen file set, which must be source_ref (the pool's) when given. Raises
    NotImplementedError (stages.StageDatasetNotConfigured) while a stage's file set has no version, so the round holds with
    a clear reason instead of playing the wrong task."""
    if stage == stages.Stage.MATHS:
        return await create_affine_grpo_task(
            config,
            hours_to_complete=hours,
            training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND,
            pinned_build_id=pinned_build_id,
        )
    from validator.tasks.synthetics import scheduler

    return await scheduler.create_side_stage_task(config, stage, hours, source_ref=source_ref)


async def create_side_round_task(
    tournament_id: str,
    round_number: int,
    hotkeys: list[str],
    config: Config,
    start_model_repo: str | None = None,
    hours: float | None = None,
    answers_urls: dict[str, str] | None = None,
) -> SideRoundTask:
    """Create round round_number's task of a side tournament for hotkeys (the players entering it, the boss included), or
    raise SideRoundError.

    The stage is the round's (stages.stage_of_round). start_model_repo is the model every player starts from (the relay);
    None or the task's own model means no per-player starting model. hours is read at call time: None is
    SIDE_ROUND_HOURS, the final passes SIDE_FINAL_HOURS (which also puts it on 8xH100, gpu_requirements). A maths task's
    build must be the one its pool was drawn from, else the task is deleted; an IF or code task's question set must
    be the pool's (side_pool.source_ref), and a set not configured yet raises SideRoundError. answers_urls (hotkey ->
    the player's cleaned answers file of the round's stage) is set on each player's node before the task is registered,
    so no player trains without it; a player not in it trains on the plain train file (the boss, or a stage file that
    was rejected)."""
    psql_db = config.psql_db
    if round_number not in SIDE_ROUND_NUMBERS:
        raise SideRoundError(f"Side tournaments play rounds {SIDE_ROUND_NUMBERS}, not {round_number}")
    stage = stages.stage_of_round(round_number)
    hours = SIDE_ROUND_HOURS if hours is None else hours
    tournament = await tournament_sql.get_tournament(tournament_id, psql_db)
    if tournament is None or tournament.tournament_type != TournamentType.AFFINE_ANSWERS:
        raise SideRoundError(f"{tournament_id} is not an affine answers side tournament")
    if await _round_task_id(tournament_id, round_number, psql_db) is not None:
        raise SideRoundError(f"Side round {round_number} of {tournament_id} already has its task")
    split = round_split(round_number)
    pool = await side_sql.get_side_pool(tournament_id, psql_db, split=split, stage=stage.value)
    if not pool:
        raise SideRoundError(f"{tournament_id} has no {split} questions drawn for stage {stage.value}")
    pool_builds = {row.get("build_id") for row in pool}
    players_in = list(dict.fromkeys(hotkeys))
    if not players_in:
        raise SideRoundError(f"No player for side round {round_number} of {tournament_id}")
    starting_model = start_model_repo if start_model_repo and start_model_repo != BASE_START_MODEL else None
    if starting_model is not None:
        try:
            rejection = await full_model_rejection(starting_model)
        except RepositoryNotFoundError:
            rejection = "the repo does not exist"
        if rejection is not None:
            raise SideRoundError(f"Round {round_number}'s start model {starting_model} is not full weights: {rejection}")

    pinned_build_id = None
    if stage == stages.Stage.MATHS:
        if len(pool_builds) != 1 or None in pool_builds:
            raise SideRoundError(f"{tournament_id}'s maths pool comes from {len(pool_builds)} Affine builds, not one")
        pinned_build_id = next(iter(pool_builds))
    try:
        source_refs = {row.get("source_ref") for row in pool}
        source_ref = next(iter(source_refs)) if stage != stages.Stage.MATHS and len(source_refs) == 1 else None
        if stage != stages.Stage.MATHS and (len(source_refs) != 1 or source_ref is None):
            raise SideRoundError(f"{tournament_id}'s {stage.value} pool comes from {sorted(map(str, source_refs))}, not one set")
        task = await create_stage_task(config, stage, hours, pinned_build_id, source_ref)
    except (NotImplementedError, ValueError) as e:
        raise SideRoundError(str(e)) from e
    task_id = str(task.task_id)
    if stage == stages.Stage.MATHS:
        build = await get_affine_grpo_task_build(task.task_id, psql_db)
        if build is None or {build.build_id} != pool_builds:
            await task_sql.delete_task(task.task_id, psql_db)
            raise SideRoundError(
                f"The Affine build {build.build_id if build else None} is not the pool's ({sorted(pool_builds)}); task deleted"
            )

    round_id = await _ensure_round_row(tournament_id, round_number, psql_db)
    players: dict[str, str | None] = {}
    left_out: dict[str, str] = {}
    for hotkey in players_in:
        node = await get_node_by_hotkey(hotkey, psql_db)
        if node is None:
            left_out[hotkey] = "no node for the hotkey"
            continue
        await task_sql.assign_node_to_task(task_id, node, psql_db)
        await task_sql.set_expected_repo_name(
            task_id, node, psql_db, side_round_expected_repo_name(tournament_id, task_id, hotkey)
        )
        if starting_model is not None:
            await task_sql.set_starting_model_repo(task_id, hotkey, starting_model, psql_db)
        if answers_urls and answers_urls.get(hotkey):
            await task_sql.set_answers_url(task_id, hotkey, answers_urls[hotkey], psql_db)
        players[hotkey] = starting_model
    if not players:
        await task_sql.delete_task(task.task_id, psql_db)
        raise SideRoundError(f"No player of side round {round_number} of {tournament_id} has a node: {left_out}; task deleted")

    group_id = await _ensure_group_row(round_id, list(players), psql_db)
    # Last: this row releases the task's prep (preparation._side_round_pool).
    await tournament_sql.add_tournament_tasks(
        [TournamentTask(tournament_id=tournament_id, round_id=round_id, task_id=task_id, group_id=group_id)], psql_db
    )
    for hotkey, reason in left_out.items():
        logger.warning(f"Side round {round_number} of {tournament_id}: {hotkey[:8]} left out: {reason}")
    logger.info(
        f"Side round {round_number} ({stage.value}) of {tournament_id}: task {task_id}, {len(players)} players from "
        f"{start_model_repo or BASE_START_MODEL}, {len(left_out)} left out"
    )
    return SideRoundTask(round_id=round_id, task=task, players=players, left_out=left_out)
