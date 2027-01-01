"""Public response models.

These are allowlists: any field not declared here is dropped before a response leaves, so a
private field the validator adds later (training repos, tokens) is never relayed by accident.
Types are deliberately loose (str instead of enums, dicts for nested stats) so a new value on
the validator cannot turn a public endpoint into a 500.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field


class PublicModel(BaseModel):
    model_config = ConfigDict(extra="ignore", protected_namespaces=())


# Auditing


class HotkeyDetails(PublicModel):
    hotkey: str
    submission_id: str | None = None
    quality_score: float | None = None
    test_loss: float | None = None
    synth_loss: float | None = None
    repo: str | None = None
    rank: int | None = None
    score_reason: str | None = None
    offer_response: dict[str, Any] | None = None


class AuditTask(PublicModel):
    is_organic: bool
    task_id: str | None = None
    status: str
    model_id: str
    ds: str
    account_id: str | None = None
    times_delayed: int = 0
    hours_to_complete: float
    test_data: str | None = None
    training_data: str | None = None
    assigned_miners: list[int] | None = None
    miner_scores: list[float] | None = None
    training_repo_backup: str | None = None
    result_model_name: str | None = None
    created_at: datetime
    next_delay_at: datetime | None = None
    updated_at: datetime | None = None
    started_at: datetime | None = None
    termination_at: datetime | None = None
    completed_at: datetime | None = None
    n_eval_attempts: int = 0
    model_params_count: int = 0
    backend: str | None = None
    yarn_factor: int | None = None
    augmentation_config: dict[str, Any] | None = None
    augmented_model_id: str | None = None
    baseline_stats: dict[str, Any] | None = None
    training_start_point: str | None = None
    task_type: str
    trained_model_repository: str | None = None
    synthetic_data: str | None = None


class InstructTextAuditTask(AuditTask):
    field_instruction: str | None = None
    field_system: str | None = None
    field_input: str | None = None
    field_output: str | None = None
    format: str | None = None
    no_input_format: str | None = None
    system_format: str | None = None
    file_format: str | None = None
    use_kl: bool = False
    kl_coef: float | None = None


class ChatAuditTask(AuditTask):
    chat_template: str | None = None
    chat_column: str | None = None
    chat_role_field: str | None = None
    chat_content_field: str | None = None
    chat_user_reference: str | None = None
    chat_assistant_reference: str | None = None
    file_format: str | None = None


class DpoAuditTask(AuditTask):
    field_prompt: str | None = None
    field_chosen: str | None = None
    field_rejected: str | None = None
    field_system: str | None = None
    prompt_format: str | None = None
    chosen_format: str | None = None
    rejected_format: str | None = None
    file_format: str | None = None


class GrpoAuditTask(AuditTask):
    field_prompt: str | None = None
    reward_functions: list[dict[str, Any]] = Field(default_factory=list)
    extra_column: str | None = None
    field_rollouts: str | None = None
    field_sft: str | None = None
    system_prompt: str | None = None
    file_format: str | None = None


class ImageAuditTask(AuditTask):
    image_text_pairs: list[dict[str, Any]] | None = None
    model_type: str | None = None
    trigger_word: str | None = None
    eval_seed: int | None = Field(default=None, description="Seed of the evaluation noise. Published once the task finishes.")


class EnvAuditTask(AuditTask):
    environment_names: list[str] = Field(default_factory=list)
    environment_weights: list[dict[str, Any]] = Field(default_factory=list)
    eval_seed: int | None = None


class AuditTaskWithHotkeyDetails(AuditTask):
    hotkey_details: list[HotkeyDetails] = Field(default_factory=list)


class InstructTextAuditTaskWithHotkeyDetails(InstructTextAuditTask):
    hotkey_details: list[HotkeyDetails] = Field(default_factory=list)


class ChatAuditTaskWithHotkeyDetails(ChatAuditTask):
    hotkey_details: list[HotkeyDetails] = Field(default_factory=list)


class DpoAuditTaskWithHotkeyDetails(DpoAuditTask):
    hotkey_details: list[HotkeyDetails] = Field(default_factory=list)


class GrpoAuditTaskWithHotkeyDetails(GrpoAuditTask):
    hotkey_details: list[HotkeyDetails] = Field(default_factory=list)


class ImageAuditTaskWithHotkeyDetails(ImageAuditTask):
    hotkey_details: list[HotkeyDetails] = Field(default_factory=list)


class EnvAuditTaskWithHotkeyDetails(EnvAuditTask):
    hotkey_details: list[HotkeyDetails] = Field(default_factory=list)


_TASKS: dict[str, type[AuditTask]] = {
    "InstructTextTask": InstructTextAuditTask,
    "TextTask": InstructTextAuditTask,
    "ChatTask": ChatAuditTask,
    "DpoTask": DpoAuditTask,
    "GrpoTask": GrpoAuditTask,
    "ImageTask": ImageAuditTask,
    "EnvTask": EnvAuditTask,
}

_TASKS_WITH_HOTKEYS: dict[str, type[AuditTask]] = {
    "InstructTextTask": InstructTextAuditTaskWithHotkeyDetails,
    "TextTask": InstructTextAuditTaskWithHotkeyDetails,
    "ChatTask": ChatAuditTaskWithHotkeyDetails,
    "DpoTask": DpoAuditTaskWithHotkeyDetails,
    "GrpoTask": GrpoAuditTaskWithHotkeyDetails,
    "ImageTask": ImageAuditTaskWithHotkeyDetails,
    "EnvTask": EnvAuditTaskWithHotkeyDetails,
}


def audit_task(raw: dict[str, Any], *, with_hotkeys: bool = False) -> dict[str, Any]:
    """Filter one validator task dict to its public fields, chosen by task type."""
    if with_hotkeys:
        model = _TASKS_WITH_HOTKEYS.get(str(raw.get("task_type")), AuditTaskWithHotkeyDetails)
    else:
        model = _TASKS.get(str(raw.get("task_type")), AuditTask)
    return model.model_validate(raw).model_dump(mode="json")


class ScoresUrlResponse(PublicModel):
    url: str


# Tournaments and transfers


class TournamentBalanceResponse(PublicModel):
    coldkey: str
    balance_rao: int
    total_sent_rao: int
    transfer_count: int
    last_transfer_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class TournamentFeesResponse(PublicModel):
    text_tournament_fee_rao: int
    image_tournament_fee_rao: int
    environment_tournament_fee_rao: int | None = None
    quant_tournament_fee_rao: int | None = None


class TournamentParticipantPublic(PublicModel):
    hotkey: str
    eliminated_in_round_id: str | None = None
    final_position: int | None = None


class TournamentPvPPairResult(PublicModel):
    hotkey_a: str
    hotkey_b: str
    environment_name: str
    hotkey_a_wins: int
    hotkey_b_wins: int
    draws: int
    total_games: int


class TournamentPvPIndividualScore(PublicModel):
    hotkey: str
    environment_name: str
    score: float


class PairedExampleWinsPublic(PublicModel):
    hotkey_a: str
    hotkey_b: str
    hotkey_a_wins: int
    hotkey_b_wins: int
    ties: int
    n_examples: int
    deadzone_nats: float
    # What deadzone_nats is measured in: "nats", or "pass_rate" (points of a GRPO score, 0.01 is one point).
    unit: str = "nats"


class PairedLossComparisonPublic(PublicModel):
    n_examples: int
    n_decided: int
    challenger_example_wins: int
    boss_example_wins: int
    win_rate: float
    win_rate_lower_bound: float
    mean_gap_nats: float
    mean_gap_lower_bound: float
    challenger_won: bool
    is_draw: bool = False
    reason: str
    # 0.0 when the rule has no win-rate test (a GRPO task).
    required_win_rate: float
    required_mean_gap_nats: float
    deadzone_nats: float | None = None
    # What the *_nats fields are measured in: "nats", or "pass_rate" (points of a GRPO score, 0.01 is one point).
    unit: str = "nats"


class BossComparisonPublic(PublicModel):
    hotkey: str
    outcome: str
    paired: PairedLossComparisonPublic | None = None


class TournamentTaskScorePublic(PublicModel):
    task_id: str
    group_id: str | None = None
    pair_id: str | None = None
    winner: str | None = None
    participant_scores: list[dict[str, Any]] = Field(default_factory=list)
    task_type: str | None = None
    environment_names: list[str] | None = None
    pvp_pair_results: list[TournamentPvPPairResult] | None = None
    pvp_individual_scores: list[TournamentPvPIndividualScore] | None = None
    paired_example_wins: PairedExampleWinsPublic | None = None
    boss_comparisons: list[BossComparisonPublic] | None = None
    # A freeform compression task's loss rule, in the unit it was set in ("ratio" or "nats"); None on other tasks.
    # Ratio: ln P = penalty_curvature x max(0, test_loss / reference_loss - knee)^2, out above cap.
    # Nats: ln P = penalty_curvature_nats x max(0, test_loss - reference_loss - budget_nats)^2, out above cap_nats.
    penalty_unit: str | None = None
    knee: float | None = None
    cap: float | None = None
    penalty_curvature: float | None = None
    budget_nats: float | None = None
    cap_nats: float | None = None
    penalty_curvature_nats: float | None = None


class TournamentRoundPublic(PublicModel):
    round_id: str
    round_number: int
    round_type: str
    is_final_round: bool
    status: str
    participants: list[str] = Field(default_factory=list)
    tasks: list[TournamentTaskScorePublic] = Field(default_factory=list)


class TournamentFinalScorePublic(PublicModel):
    hotkey: str
    score: float | None = None


class BossHeadToHeadPublic(PublicModel):
    hotkey: str
    # 2 or 3; None on a row stored only for the Affine task prize (always a miner outside the top three).
    final_position: int | None = None
    task_id: str
    round_number: int
    outcome: str
    # The task is an Affine task. False on rows stored before the flag existed, and on rows stored after the tournament's
    # Affine task prize was decided (a place filled later).
    is_affine_task: bool = False
    # The miner has the best score on this Affine task among the miners other than the boss; with a "win" outcome it
    # earns the Affine task prize, on top of any place share, unless it holds 1st.
    affine_top_scorer: bool = False


class PaidPlaceSharePublic(PublicModel):
    # None for a miner outside the top three paid only an Affine task prize.
    position: int | None = None
    hotkey: str
    # The miner's whole share of the tournament's pool: its place share plus any Affine task prize. Who it is paid to is
    # not resolved here: when the place share goes to the boss (the per-contender rule), the prize part is still paid to
    # the miner.
    share: float
    # Wins against the boss of this place, Affine tasks included.
    bonus_wins: int = 0
    # How many of bonus_wins were on an Affine task; for a tournament with the Affine task prize they add no bonus.
    affine_bonus_wins: int = 0
    # Affine task prizes included in share, each paid on top of the place share (2nd's 25% maximum does not apply to it).
    affine_prizes: int = 0


class CascadeStartModelPublic(PublicModel):
    repo: str
    revision: str | None = None


class CascadeStageEntrantPublic(PublicModel):
    hotkey: str
    score: float | None = None
    rank: int | None = None
    advanced: bool = False
    rejected: bool = False


class CascadeStagePublic(PublicModel):
    round_number: int
    stage: str
    status: str
    published_at: datetime | None = None
    n_questions: int | None = None
    start_model: CascadeStartModelPublic | None = None
    entrants: list[CascadeStageEntrantPublic] = Field(default_factory=list)
    winner_hotkey: str | None = None
    carried_forward: bool = False
    gates_passed: bool | None = None


class CascadeCrownComparisonPublic(PublicModel):
    benchmark: str
    label: str
    challenger_score: float | None = None
    boss_score: float | None = None
    delta: float | None = None
    lower_bound: float | None = None
    outcome: str
    crown_outcome: str | None = None


class CascadeFinalPublic(PublicModel):
    challenger_hotkey: str | None = None
    runner_up_hotkey: str | None = None
    comparisons: list[CascadeCrownComparisonPublic] = Field(default_factory=list)
    wins: int = 0
    needed: int | None = None
    of: int = 0
    verdict: str = "pending"
    verdict_text: str | None = None
    champion_hotkey: str | None = None


class CascadePrizePublic(PublicModel):
    emission_share: float
    final: bool = False
    places: list[PaidPlaceSharePublic] = Field(default_factory=list)
    of_total: float | None = None


class CascadePoolSeedPublic(PublicModel):
    stage: str
    seed: str
    build_id: int | None = None
    source_ref: str | None = None
    pool_excluded_sha256: str | None = None
    candidates_sha256: str | None = None
    split_sizes: dict[str, int] = Field(default_factory=dict)


class CascadePoolSeedsResponse(PublicModel):
    tournament_id: str
    stages: list[CascadePoolSeedPublic] = Field(default_factory=list)


class CascadeDetailsPublic(PublicModel):
    week_one: bool
    boss_hotkey: str | None = None
    boss_tournament_id: str | None = None
    stages: list[CascadeStagePublic] = Field(default_factory=list)
    final: CascadeFinalPublic = Field(default_factory=CascadeFinalPublic)
    prize: CascadePrizePublic


class TournamentDetailsPublicResponse(PublicModel):
    tournament_id: str
    tournament_type: str
    status: str
    base_winner_hotkey: str | None = None
    winner_hotkey: str | None = None
    participants: list[TournamentParticipantPublic] = Field(default_factory=list)
    rounds: list[TournamentRoundPublic] = Field(default_factory=list)
    final_scores: list[TournamentFinalScorePublic] = Field(default_factory=list)
    text_tournament_weight: float | None = None
    image_tournament_weight: float | None = None
    environment_tournament_weight: float | None = None
    quant_tournament_weight: float | None = None
    boss_round_performance: list["TaskPerformanceDifference"] | None = None
    sync_performance: list[dict[str, Any]] | None = None
    boss_head_to_heads: list[BossHeadToHeadPublic] = Field(default_factory=list)
    place_shares: list[PaidPlaceSharePublic] = Field(default_factory=list)
    cascade_tournament_weight: float | None = None
    cascade: CascadeDetailsPublic | None = None


class LatestTournamentsDetailsPublicResponse(PublicModel):
    text: TournamentDetailsPublicResponse | None = None
    image: TournamentDetailsPublicResponse | None = None
    environment: TournamentDetailsPublicResponse | None = None
    quant: TournamentDetailsPublicResponse | None = None
    cascade: TournamentDetailsPublicResponse | None = None


class ActiveTournamentParticipantPublic(PublicModel):
    hotkey: str


class ActiveTournamentPublic(PublicModel):
    tournament_id: str
    tournament_type: str
    status: str
    participants: list[ActiveTournamentParticipantPublic] = Field(default_factory=list)
    created_at: datetime | None = None


class ActiveTournamentsResponse(PublicModel):
    text: ActiveTournamentPublic | None = None
    image: ActiveTournamentPublic | None = None
    environment: ActiveTournamentPublic | None = None
    quant: ActiveTournamentPublic | None = None
    cascade: ActiveTournamentPublic | None = None


class NextTournamentInfoPublic(PublicModel):
    tournament_type: str
    tournament_status: str | None = None
    current_round_number: int | None = None
    next_start_date: datetime | None = None
    next_end_date: datetime | None = None
    interval_hours: int | None = None
    scheduled_day_of_week: int | None = None
    scheduled_hour: int | None = None
    scheduled_minute: int | None = None


class NextTournamentDatesResponse(PublicModel):
    text: NextTournamentInfoPublic | None = None
    image: NextTournamentInfoPublic | None = None
    environment: NextTournamentInfoPublic | None = None
    quant: NextTournamentInfoPublic | None = None


class TournamentHistoryEntryPublic(PublicModel):
    tournament_id: str
    tournament_type: str
    status: str
    winner_hotkey: str | None = None
    base_winner_hotkey: str | None = None
    created_at: datetime | None = None


class TournamentHistoryResponse(PublicModel):
    tournaments: list[TournamentHistoryEntryPublic] = Field(default_factory=list)


# Performance


class MinerEmissionWeight(PublicModel):
    hotkey: str
    rank: int
    weight: float


class TournamentBurnData(PublicModel):
    text_burn_proportion: float
    image_burn_proportion: float
    environment_burn_proportion: float | None = None
    quant_burn_proportion: float | None = None
    text_tournament_weight: float
    image_tournament_weight: float
    environment_tournament_weight: float | None = None
    quant_tournament_weight: float | None = None
    cascade_tournament_weight: float | None = None
    burn_weight: float


class TournamentWeightsResponse(PublicModel):
    burn_data: TournamentBurnData
    text_top_miners: list[MinerEmissionWeight] = Field(default_factory=list)
    image_top_miners: list[MinerEmissionWeight] = Field(default_factory=list)
    environment_top_miners: list[MinerEmissionWeight] | None = None
    quant_top_miners: list[MinerEmissionWeight] = Field(default_factory=list)


class WeightProjection(PublicModel):
    days: int
    weight: float
    total_alpha: float


class TournamentProjection(PublicModel):
    tournament_type: str
    current_champion_decay: float
    initial_weight: float
    projections: list[WeightProjection]
    placement: str = "champion"
    dethrone_threshold: float = 0.0


class WeightProjectionResponse(PublicModel):
    percentage_improvement: float
    text_projection: TournamentProjection
    image_projection: TournamentProjection
    quant_projection: TournamentProjection | None = None


class MultiWeightProjectionResponse(PublicModel):
    projections: list[WeightProjectionResponse]


class TaskPerformanceDifference(PublicModel):
    task_id: str
    task_type: str
    boss_score: float | None = None
    challenger_score: float | None = None
    threshold_used: float
    performance_difference: float | None = None
    challenger_won: bool
    paired_comparison: PairedLossComparisonPublic | None = None
    decision_reason: str | None = None
    within_allowed_loss: bool | None = None


class BossBattleResponse(PublicModel):
    text_tournament_id: str | None = None
    text_performance_differences: list[TaskPerformanceDifference] = Field(default_factory=list)
    image_tournament_id: str | None = None
    image_performance_differences: list[TaskPerformanceDifference] = Field(default_factory=list)
    environment_tournament_id: str | None = None
    environment_performance_differences: list[TaskPerformanceDifference] | None = None
    quant_tournament_id: str | None = None
    quant_performance_differences: list[TaskPerformanceDifference] = Field(default_factory=list)
