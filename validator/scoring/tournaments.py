
import itertools
import math
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timezone

import validator.scoring.constants as cts
from core.constants.environments import EnvironmentName
from core.logging import get_logger
from core.models.pvp_models import PvPGroupResults
from validator.scoring.models import EnvironmentWeight
from validator.scoring.models import EnvMinerScores
from validator.scoring.models import GroupStagePoints
from validator.scoring.models import PairwiseOutcome
from validator.scoring.models import TournamentScore
from validator.scoring.models import TournamentTypeResult
from validator.tournament.models import CascadeTournamentData
from validator.tournament.models import PaidPlaceShare
from validator.tournament.models import PlaceBonusWins
from validator.tournament.models import TournamentResultsWithWinners
from validator.tournament.models import TournamentType


logger = get_logger(__name__)


# --- Universal pairwise scoring ---


def accumulate_points(
    outcomes: list[PairwiseOutcome],
    hotkeys: list[str],
    weights: list[EnvironmentWeight] | None = None,
) -> list[GroupStagePoints]:
    """Universal 3/1/0 accumulator. Works with outcomes from any eval type.

    Weights are per-environment multipliers (default 1.0 = uniform).
    Returns list sorted by points descending.
    """
    weight_map = {w.environment: w.weight for w in weights} if weights else {}
    points = {hotkey: 0.0 for hotkey in hotkeys}

    for outcome in outcomes:
        weight = weight_map.get(outcome.environment, 1.0)

        if outcome.winner == outcome.hotkey_a:
            points[outcome.hotkey_a] += cts.PVP_ENV_WIN_POINTS * weight
        elif outcome.winner == outcome.hotkey_b:
            points[outcome.hotkey_b] += cts.PVP_ENV_WIN_POINTS * weight
        elif outcome.winner is None:
            points[outcome.hotkey_a] += cts.PVP_ENV_DRAW_POINTS * weight
            points[outcome.hotkey_b] += cts.PVP_ENV_DRAW_POINTS * weight

    standings = [GroupStagePoints(hotkey=hk, points=pts) for hk, pts in points.items()]
    standings.sort(key=lambda s: s.points, reverse=True)
    return standings


# --- Rank-normalized environment combination ---


def _rank_quantiles(scores: dict[str, float], hotkeys: list[str]) -> dict[str, float]:
    """Map per-miner scores to average-rank quantiles in [0, 1] within one environment.

    The lowest scorer gets 0.0, the highest 1.0, and ties share their mean quantile.
    A single miner or all-tied environment gets 0.5 for everyone, which is neutral.
    """
    n = len(hotkeys)
    if n <= 1:
        return {hk: 0.5 for hk in hotkeys}

    ordered = sorted(hotkeys, key=lambda hk: scores.get(hk, 0.0))
    quantiles: dict[str, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores.get(ordered[j + 1], 0.0) == scores.get(ordered[i], 0.0):
            j += 1
        avg_rank = (i + j) / 2.0
        for k in range(i, j + 1):
            quantiles[ordered[k]] = avg_rank / (n - 1)
        i = j + 1
    return quantiles


def rank_weighted_standings(
    env_scores: list[EnvMinerScores],
    hotkeys: list[str],
    weights: list[EnvironmentWeight] | None = None,
) -> list[GroupStagePoints]:
    """Combine per-environment miner scores via rank normalization.

    Each environment's raw scores are converted to rank quantiles before combining,
    so configured environment weights are not distorted by score scale or spread.
    Missing miners score 0.0 in that environment, which is a bounded last-place penalty.
    """
    weight_map = {w.environment: w.weight for w in weights} if weights else {}
    quantiles = {env.environment: _rank_quantiles(env.scores_by_hotkey, hotkeys) for env in env_scores}

    total_weight = sum(weight_map.get(env.environment, 1.0) for env in env_scores) or 1.0
    points: dict[str, float] = {}
    for hotkey in hotkeys:
        points[hotkey] = sum(
            weight_map.get(env.environment, 1.0) * quantiles[env.environment][hotkey] for env in env_scores
        ) / total_weight

    standings = [GroupStagePoints(hotkey=hotkey, points=points[hotkey]) for hotkey in hotkeys]
    standings.sort(key=lambda s: s.points, reverse=True)
    return standings


def pvp_results_to_winrates(group_results: PvPGroupResults) -> list[EnvMinerScores]:
    """Convert PvP group results to per-environment miner win rates."""
    wins: dict[EnvironmentName, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    games: dict[EnvironmentName, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for pair in group_results.pair_results:
        for env_name, result in pair.results.items():
            played = result.model_a_wins + result.model_b_wins + result.draws
            wins[env_name][pair.hotkey_a] += result.model_a_wins + 0.5 * result.draws
            wins[env_name][pair.hotkey_b] += result.model_b_wins + 0.5 * result.draws
            games[env_name][pair.hotkey_a] += played
            games[env_name][pair.hotkey_b] += played

    return [
        EnvMinerScores(
            environment=env_name,
            scores_by_hotkey={
                hotkey: (wins[env_name][hotkey] / env_games[hotkey] if env_games[hotkey] else 0.0)
                for hotkey in group_results.hotkeys
            },
        )
        for env_name, env_games in games.items()
    ]


# --- PvP → pairwise ---


def pvp_results_to_pairwise(group_results: PvPGroupResults) -> list[PairwiseOutcome]:
    """Convert PvP pair results into universal pairwise outcomes."""
    outcomes: list[PairwiseOutcome] = []

    for pair in group_results.pair_results:
        for env_name, env_result in pair.results.items():
            if env_result.model_a_wins > env_result.model_b_wins:
                winner = pair.hotkey_a
            elif env_result.model_b_wins > env_result.model_a_wins:
                winner = pair.hotkey_b
            else:
                winner = None

            outcomes.append(PairwiseOutcome(
                hotkey_a=pair.hotkey_a,
                hotkey_b=pair.hotkey_b,
                environment=env_name,
                winner=winner,
            ))

    return outcomes


# --- Individual scores → pairwise ---


def individual_scores_to_pairwise(
    scores_by_hotkey: dict[str, float],
    environment: EnvironmentName,
    win_margin: float = cts.INDIVIDUAL_WIN_MARGIN,
) -> list[PairwiseOutcome]:
    """Convert independent scores into pairwise outcomes.

    A must exceed B by win_margin (fractional) to count as a win.
    Scores within the margin = draw.
    """
    hotkeys = list(scores_by_hotkey.keys())
    outcomes: list[PairwiseOutcome] = []

    for hotkey_a, hotkey_b in itertools.combinations(hotkeys, 2):
        score_a = scores_by_hotkey[hotkey_a]
        score_b = scores_by_hotkey[hotkey_b]
        threshold = abs(score_b) * win_margin

        if score_a > score_b + threshold:
            winner = hotkey_a
        elif score_b > score_a + threshold:
            winner = hotkey_b
        else:
            winner = None

        outcomes.append(PairwiseOutcome(
            hotkey_a=hotkey_a,
            hotkey_b=hotkey_b,
            environment=environment,
            winner=winner,
        ))

    return outcomes


# --- Convenience: PvP group results → standings ---


def compute_pvp_tournament_points(
    group_results: PvPGroupResults,
    weights: list[EnvironmentWeight] | None = None,
) -> list[GroupStagePoints]:
    """Convert PvP group results into per-hotkey tournament points.

    Convenience wrapper: pvp_results_to_pairwise → accumulate_points.
    """
    outcomes = pvp_results_to_pairwise(group_results)
    return accumulate_points(outcomes, group_results.hotkeys, weights)


def calculate_tournament_type_scores_from_data(
    tournament_type: TournamentType,
    tournament_data: TournamentResultsWithWinners | None,
    type_weight: float,
) -> TournamentTypeResult:
    """Calculate tournament scores from tournament data without database access.

    ``type_weight`` is this type's emission base. It is the participation-driven dynamic split
    (validator.scoring.emission_balance), not the static anchor, so the caller resolves it and
    passes it in — this function stays DB-free.
    """
    if not tournament_data:
        return TournamentTypeResult(scores=[], prev_winner_hotkey=None, prev_winner_won_final=False)

    score_dict = {}
    prev_winner_won_final = False

    # Resolve EMISSION_BURN_HOTKEY placeholder to the real defending champion hotkey
    winner_hk = tournament_data.winner_hotkey
    base_hk = tournament_data.base_winner_hotkey
    if winner_hk == cts.EMISSION_BURN_HOTKEY and base_hk:
        actual_winner_hotkey = base_hk
    else:
        actual_winner_hotkey = winner_hk
    if tournament_data.winner_hotkey == cts.EMISSION_BURN_HOTKEY and tournament_data.base_winner_hotkey:
        logger.info(f"Swapped EMISSION_BURN_HOTKEY with actual defending champion: {actual_winner_hotkey}")

    for round_result in tournament_data.rounds:
        round_number = round_result.round_number
        is_final_round = round_result.is_final_round

        # Round 1 is the entry/group round: it decides who advances but does not earn emissions.
        if round_number <= 1:
            continue

        for task in round_result.tasks:
            winner = task.winner

            if is_final_round and actual_winner_hotkey and winner == actual_winner_hotkey:
                prev_winner_won_final = True

            # Also check if winner is EMISSION_BURN_HOTKEY (placeholder for defending champion)
            if is_final_round and winner == cts.EMISSION_BURN_HOTKEY and tournament_data.base_winner_hotkey:
                prev_winner_won_final = True

            if tournament_type == TournamentType.ENVIRONMENT:
                ranked_participants = []
                for participant in task.participant_scores:
                    hotkey = participant.get("hotkey")
                    test_loss = participant.get("test_loss")
                    if hotkey == actual_winner_hotkey:
                        continue
                    if hotkey == cts.EMISSION_BURN_HOTKEY and tournament_data.base_winner_hotkey:
                        continue
                    if test_loss is None or test_loss == 0:
                        continue
                    ranked_participants.append((hotkey, test_loss))

                ranked_participants.sort(key=lambda x: x[1], reverse=True)

                total_participants = len(ranked_participants)
                for rank, (hotkey, _) in enumerate(ranked_participants, start=1):
                    points = round_number * type_weight * (total_participants - rank + 1) / total_participants
                    if hotkey not in score_dict:
                        score_dict[hotkey] = 0
                    score_dict[hotkey] += points

            else:
                # Exclude both the actual winner and EMISSION_BURN_HOTKEY (if it's the placeholder) from earning points
                if (
                    winner
                    and winner != actual_winner_hotkey
                    and not (winner == cts.EMISSION_BURN_HOTKEY and tournament_data.base_winner_hotkey)
                ):
                    if winner not in score_dict:
                        score_dict[winner] = 0
                    score_dict[winner] += round_number * type_weight

    scores = [TournamentScore(hotkey=hotkey, score=score) for hotkey, score in score_dict.items()]

    return TournamentTypeResult(
        scores=scores, prev_winner_hotkey=actual_winner_hotkey, prev_winner_won_final=prev_winner_won_final
    )


@dataclass(frozen=True)
class PlaceShareRule:
    """How a type's pool is split over its paid places: how many places are paid, the base share, the bonus per win
    against the boss and the maximum share of 2nd and of 3rd place, and the Affine task prize. 1st is paid the rest.

    ``affine_task_prize`` None: no prize, and a win on an Affine task is a win like any other."""

    paid_ranks: int
    second_base: float
    second_win_bonus: float
    second_max: float
    third_base: float = 0.0
    third_win_bonus: float = 0.0
    third_max: float = 0.0
    affine_task_prize: float | None = None


PLACE_SHARES = PlaceShareRule(
    paid_ranks=cts.TOURNAMENT_PAID_RANKS,
    second_base=cts.TOURNAMENT_SECOND_PLACE_BASE_SHARE,
    second_win_bonus=cts.TOURNAMENT_SECOND_PLACE_WIN_BONUS,
    second_max=cts.TOURNAMENT_SECOND_PLACE_MAX_SHARE,
    affine_task_prize=cts.TOURNAMENT_AFFINE_TASK_PRIZE_SHARE,
)
LEGACY_PLACE_SHARES = PlaceShareRule(
    paid_ranks=cts.LEGACY_TOURNAMENT_PAID_RANKS,
    second_base=cts.LEGACY_TOURNAMENT_SECOND_PLACE_BASE_SHARE,
    second_win_bonus=cts.LEGACY_TOURNAMENT_SECOND_PLACE_WIN_BONUS,
    second_max=cts.LEGACY_TOURNAMENT_SECOND_PLACE_MAX_SHARE,
    third_base=cts.LEGACY_TOURNAMENT_THIRD_PLACE_BASE_SHARE,
    third_win_bonus=cts.LEGACY_TOURNAMENT_THIRD_PLACE_WIN_BONUS,
    third_max=cts.LEGACY_TOURNAMENT_THIRD_PLACE_MAX_SHARE,
)


def created_under_fixed_split(created_at: datetime | None) -> bool:
    """Whether a tournament created at ``created_at`` falls under the fixed emission split and its place shares: created at
    or after cts.EMISSION_SPLIT_EFFECTIVE_FROM. A naive timestamp is UTC. An unknown creation time (None) does not."""
    return _created_from(created_at, cts.EMISSION_SPLIT_EFFECTIVE_FROM)


def created_under_cascade_split(created_at: datetime | None) -> bool:
    """Whether a tournament created at ``created_at`` falls under the Cascade emission split: created at or after
    cts.EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM. A naive timestamp is UTC. An unknown creation time (None) does not."""
    return _created_from(created_at, cts.EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM)


def _created_from(created_at: datetime | None, effective_from: datetime) -> bool:
    if created_at is None:
        return False
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return created_at >= effective_from


def place_share_rule(created_at: datetime | None) -> PlaceShareRule:
    """The place shares a tournament is paid for as long as it is paid, decided by when it was created and nothing else:
    PLACE_SHARES at or after cts.EMISSION_SPLIT_EFFECTIVE_FROM, LEGACY_PLACE_SHARES before it or when unknown."""
    return PLACE_SHARES if created_under_fixed_split(created_at) else LEGACY_PLACE_SHARES


def _place_bonus_share(base: float, win_bonus: float, maximum: float, wins: int, affine_wins: int, rule: PlaceShareRule) -> float:
    """A place's own share: its base plus a bonus per win against the boss, at most its maximum. Under a rule with the
    Affine task prize a win on an Affine task earns no bonus here; the prize is paid apart from the place share and on top of
    its maximum (pool_split)."""
    ordinary_wins = wins if rule.affine_task_prize is None else wins - affine_wins
    return min(base + ordinary_wins * win_bonus, maximum)


@dataclass(frozen=True)
class PoolSplit:
    """A type's pool split over its paid places and the Affine task prizes; the four always sum to 1.0.

    ``prizes``: the Affine task prizes by hotkey, paid to miners in any place but 1st, 2nd included, on top of their place
    share."""

    first: float = 0.0
    second: float = 0.0
    third: float = 0.0
    prizes: dict[str, float] = field(default_factory=dict)


def _capped_prizes(
    bonus_wins: PlaceBonusWins, rule: PlaceShareRule, available: float, tournament_id: str | None
) -> dict[str, float]:
    """The Affine task prizes by hotkey, scaled down together when they would add up to more than ``available`` (what 1st
    has left after the other places), so 1st's share is never negative."""
    if rule.affine_task_prize is None:
        return {}
    prizes = {hotkey: count * rule.affine_task_prize for hotkey, count in bonus_wins.affine_prizes.items() if count}
    total = sum(prizes.values())
    available = max(available, 0.0)
    if total > available:
        logger.warning(
            f"Tournament {tournament_id}: Affine task prizes of {total:.4f} exceed the {available:.4f} 1st place has left; "
            f"they are scaled down to it"
        )
        prizes = {hotkey: share * available / total for hotkey, share in prizes.items()}
    return prizes


def pool_split(
    paid_ranks: int,
    bonus_wins: PlaceBonusWins | None = None,
    rule: PlaceShareRule | None = None,
    tournament_id: str | None = None,
) -> PoolSplit:
    """How a type's pool is split when ``paid_ranks`` places are paid under ``rule``.

    2nd is paid the rule's base share plus its bonus for each of its wins against the boss, at most its maximum; 3rd the
    same on its own numbers, which are 0 in a rule that does not pay 3rd. Under a rule with the Affine task prize, each
    prize (bonus_wins.affine_prizes) is paid to its miner, whatever place but 1st it holds, on top of its place share. 1st
    is paid the rest, so bonuses and prizes come out of 1st and everything sums to 1.0. The prizes together never take more
    than 1st has left after 2nd and 3rd: past that they are scaled down, so no share is negative. ``bonus_wins`` None pays
    the base shares. ``rule`` None is LEGACY_PLACE_SHARES, what a tournament with no known creation time is paid
    (place_share_rule).

    With fewer paid places the pool is still paid in full: one place takes all of it (less any prize), and with two 2nd is
    paid as above and 1st takes the rest, the share a 3rd place would have had included.
    """
    rule = rule or LEGACY_PLACE_SHARES
    paid_ranks = min(paid_ranks, rule.paid_ranks)
    if paid_ranks < 1:
        return PoolSplit()
    wins = bonus_wins or PlaceBonusWins()
    second = third = 0.0
    if paid_ranks > 1:
        second = _place_bonus_share(
            rule.second_base, rule.second_win_bonus, rule.second_max, wins.second, wins.second_affine, rule
        )
    if paid_ranks > 2:
        third = _place_bonus_share(rule.third_base, rule.third_win_bonus, rule.third_max, wins.third, wins.third_affine, rule)
    prizes = _capped_prizes(wins, rule, 1.0 - second - third, tournament_id)
    first = max(1.0 - second - third - sum(prizes.values()), 0.0)
    return PoolSplit(first=first, second=second, third=third, prizes=prizes)


def place_share(
    paid_ranks: int, position: int, bonus_wins: PlaceBonusWins | None = None, rule: PlaceShareRule | None = None
) -> float:
    """Share of a type's pool paid to ``position`` as a place when ``paid_ranks`` places are paid under ``rule``
    (pool_split); an Affine task prize is not included. Positions outside the paid places, or beyond the places the rule
    pays, get 0."""
    rule = rule or LEGACY_PLACE_SHARES
    if position < 1 or position > min(paid_ranks, rule.paid_ranks):
        return 0.0
    split = pool_split(paid_ranks, bonus_wins, rule)
    return {1: split.first, 2: split.second, 3: split.third}[position]


def place_bonus_wins(tournament_data: TournamentResultsWithWinners) -> PlaceBonusWins:
    """The wins against the boss that set the shares of 2nd and 3rd place, and the Affine task prizes won, from the
    tournament's stored head-to-heads.

    An ordinary win counts only for the miner that still holds the place it was stored for. A prize follows its miner,
    not the place it was stored for: it counts for that hotkey whatever place it holds now (a later placement edit moves
    it with the miner), except when the miner now holds 1st, where it would come out of its own share. The boss's own
    placeholder never earns a bonus or a prize: when the crown was taken the old boss in 2nd is paid the base share. A
    tournament with no stored head-to-heads pays the base shares. Never raises: on any error the base shares are paid.
    """
    try:
        wins = {2: 0, 3: 0}
        affine_wins = {2: 0, 3: 0}
        prizes: dict[str, int] = {}
        for record in tournament_data.boss_head_to_heads:
            if record.hotkey == cts.EMISSION_BURN_HOTKEY:
                continue
            position = tournament_data.final_positions.get(record.hotkey)
            if record.final_position in wins and position == record.final_position and record.is_win:
                wins[record.final_position] += 1
                affine_wins[record.final_position] += record.is_affine_task
            if record.wins_affine_prize and position != 1:
                prizes[record.hotkey] = prizes.get(record.hotkey, 0) + 1
        return PlaceBonusWins(
            second=wins[2],
            third=wins[3],
            second_affine=affine_wins[2],
            third_affine=affine_wins[3],
            affine_prizes=prizes,
        )
    except Exception as e:
        logger.warning(
            f"Tournament {tournament_data.tournament_id}: boss head-to-heads could not be applied "
            f"({type(e).__name__}: {e}); the places are paid their base shares"
        )
        return PlaceBonusWins()


def tournament_scores_to_weights(
    tournament_scores: list[TournamentScore], prev_winner_hotkey: str | None, prev_winner_won_final: bool
) -> dict[str, float]:
    if not tournament_scores and not prev_winner_hotkey:
        return {}

    # Filter out zero scores
    non_zero_scores = [score for score in tournament_scores if score.score > 0]

    # If we have a previous winner, place them appropriately
    if prev_winner_hotkey:
        if prev_winner_won_final:
            # Previous winner won final round, place them 1st
            prev_winner_score = TournamentScore(hotkey=prev_winner_hotkey, score=float("inf"))
            non_zero_scores.insert(0, prev_winner_score)
        else:
            # Check if prev_winner is in the scores (meaning they participated and lost)
            # vs won by default (not in scores, won because others failed)
            prev_winner_in_scores = any(score.hotkey == prev_winner_hotkey for score in non_zero_scores)

            if prev_winner_in_scores:
                # Previous winner participated but lost final round, place them 2nd
                if len(non_zero_scores) > 0:
                    max_score = max(score.score for score in non_zero_scores)
                    prev_winner_score = TournamentScore(hotkey=prev_winner_hotkey, score=max_score - 0.1)
                    non_zero_scores.append(prev_winner_score)
            else:
                # Previous winner won by default (not in scores), place them 1st
                prev_winner_score = TournamentScore(hotkey=prev_winner_hotkey, score=float("inf"))
                non_zero_scores.insert(0, prev_winner_score)

    if not non_zero_scores:
        return {}

    # Group by score to handle ties
    score_groups = {}
    for tournament_score in non_zero_scores:
        score = tournament_score.score
        if score not in score_groups:
            score_groups[score] = []
        score_groups[score].append(tournament_score.hotkey)

    # Sort scores in descending order
    sorted_scores = sorted(score_groups.keys(), reverse=True)

    # Calculate weights
    paid_ranks = min(len(non_zero_scores), LEGACY_PLACE_SHARES.paid_ranks)
    weights = {}

    current_rank = 1
    for score in sorted_scores:
        hotkeys_with_score = score_groups[score]

        # Tied participants share the base shares of the places they jointly occupy equally
        tied_positions = range(current_rank, current_rank + len(hotkeys_with_score))
        weight = sum(place_share(paid_ranks, position) for position in tied_positions) / len(tied_positions)

        # Assign same weight to all tied participants
        for hotkey in hotkeys_with_score:
            weights[hotkey] = weight

        current_rank += len(hotkeys_with_score)

    return weights


def paid_place_shares(
    tournament_type: TournamentType, tournament_data: TournamentResultsWithWinners | None
) -> list[PaidPlaceShare]:
    """Each miner paid from a tournament with final positions: each paid place with the hotkey stored in it, its share
    being its place share plus any Affine task prize it won, then each miner paid only an Affine task prize; with the wins
    against the boss and prizes that share is set from, exactly as get_boss_round_pair_weights splits the pool (a quant
    placement override applied). Who a share is paid to (the boss's placeholder, a place redirected to the boss) is not
    resolved here."""
    if tournament_type == TournamentType.QUANT:
        tournament_data = _apply_quant_placement_override(tournament_data)
    if not tournament_data or not tournament_data.final_positions:
        return []
    rule = place_share_rule(tournament_data.created_at)
    paid_ranks = min(len(tournament_data.final_positions), rule.paid_ranks)
    bonus_wins = place_bonus_wins(tournament_data)
    split = pool_split(paid_ranks, bonus_wins, rule, tournament_data.tournament_id)
    shares_by_position = {1: split.first, 2: split.second, 3: split.third}
    wins_by_position = {2: bonus_wins.second, 3: bonus_wins.third}
    affine_wins_by_position = {2: bonus_wins.second_affine, 3: bonus_wins.third_affine}

    def prizes_of(hotkey: str) -> int:
        return bonus_wins.affine_prizes.get(hotkey, 0) if hotkey in split.prizes else 0

    places = [
        PaidPlaceShare(
            position=position,
            hotkey=hotkey,
            share=shares_by_position[position] + split.prizes.get(hotkey, 0.0),
            bonus_wins=wins_by_position.get(position, 0),
            affine_bonus_wins=affine_wins_by_position.get(position, 0),
            affine_prizes=prizes_of(hotkey),
        )
        for hotkey, position in tournament_data.final_positions.items()
        if 1 <= position <= paid_ranks
    ]
    placed = {place.hotkey for place in places}
    places.extend(
        PaidPlaceShare(
            position=tournament_data.final_positions.get(hotkey),
            hotkey=hotkey,
            share=share,
            affine_prizes=prizes_of(hotkey),
        )
        for hotkey, share in split.prizes.items()
        if hotkey not in placed
    )
    return sorted(places, key=lambda place: (place.position is None, place.position or 0))


# The final_positions-empty fallback below has no positional data at all - it derives
# "finalists" from the final round's raw task participant_scores, which for ENVIRONMENT
# can contain more than 2 hotkeys. It must stay capped at 2 regardless of TOURNAMENT_PAID_RANKS.
_NO_POSITIONS_FALLBACK_MAX_PAID_RANKS = 2


def _resolve_burn_placeholder(hotkey: str | None, base_winner_hotkey: str | None) -> str | None:
    """Map the EMISSION_BURN_HOTKEY placeholder to the real defending champion when known."""
    if hotkey == cts.EMISSION_BURN_HOTKEY and base_winner_hotkey:
        return base_winner_hotkey
    return hotkey


def _positions_paid_to_boss(tournament_data: TournamentResultsWithWinners) -> set[int]:
    """Paid places (2nd, 3rd) whose share is paid like the boss's own share: the tournament was kept by the boss
    (winner_hotkey is the EMISSION_BURN_HOTKEY placeholder) and the stored comparison says the boss's average rank over
    rounds 1-3 is strictly better than that contender's (validator/tournament/boss_rank_shares.py). Applies only when the
    contender still holds that place. Never raises: on any error every contender is paid."""
    try:
        if tournament_data.winner_hotkey != cts.EMISSION_BURN_HOTKEY:
            return set()
        positions: set[int] = set()
        for comparison in tournament_data.boss_rank_comparisons:
            held = tournament_data.final_positions.get(comparison.hotkey) == comparison.final_position
            if comparison.share_to_boss and held and comparison.final_position in (2, 3):
                positions.add(comparison.final_position)
                logger.info(f"Tournament {tournament_data.tournament_id}: {comparison.describe()}")
            elif comparison.share_to_boss:
                logger.warning(
                    f"Tournament {tournament_data.tournament_id}: stored comparison for {comparison.hotkey} names place "
                    f"{comparison.final_position}, which it does not hold; it is paid"
                )
            else:
                logger.info(f"Tournament {tournament_data.tournament_id}: {comparison.describe()}")
        return positions
    except Exception as e:
        logger.warning(
            f"Tournament {tournament_data.tournament_id}: boss rank comparisons could not be applied "
            f"({type(e).__name__}: {e}); every contender is paid"
        )
        return set()


def get_boss_round_pair_weights(tournament_data: TournamentResultsWithWinners | None) -> dict[str, float]:
    """Pay emissions only to the two boss-round finalists.

    The champion takes rank 1 and the other finalist takes rank 2; everyone eliminated
    in an earlier round earns nothing. This avoids cross-round accumulated-point ties
    that can collapse the real runner-up out of the second paid rank.

    With final_positions, each paid place gets its place_share: the base share plus the bonus for
    the wins against the boss stored for the miner holding it (place_bonus_wins). A paid place
    whose stored boss rank comparison sends its share to the boss (_positions_paid_to_boss) adds
    that place's place share, bonus included, to the champion, exactly as the boss's own rank-1
    weight is paid; the per-type fractions still sum to 1. An Affine task prize (pool_split.prizes) is paid to its miner on
    top of any place share and comes out of 1st's share, also when that miner's place share goes to the boss.
    """
    if not tournament_data:
        return {}

    base_winner = tournament_data.base_winner_hotkey
    champion = _resolve_burn_placeholder(tournament_data.winner_hotkey, base_winner)
    rule = place_share_rule(tournament_data.created_at)
    if tournament_data.final_positions:
        # Sum by resolved hotkey rather than dedup-then-reindex: a hotkey occupying more than
        # one nominal position (e.g. the defending champion's hotkey is also the literal
        # bracket entry that fought through as boss-round challenger) must receive the SUM of
        # those positions' weights. Reindexing after dropping the duplicate would shift every
        # later rank's weight up, overpaying the next real entrant at the collapsed hotkey's
        # expense - invisible with 2 paid ranks (a lone rank-1-of-1 happens to equal rank1+rank2),
        # but a real distortion once a 3rd rank is added.
        paid_ranks = min(len(tournament_data.final_positions), rule.paid_ranks)
        shares_to_boss = _positions_paid_to_boss(tournament_data)
        bonus_wins = place_bonus_wins(tournament_data)
        split = pool_split(paid_ranks, bonus_wins, rule, tournament_data.tournament_id)
        weights: dict[str, float] = {}
        for hotkey, position in tournament_data.final_positions.items():
            if position > rule.paid_ranks:
                continue
            resolved = champion if position in shares_to_boss else _resolve_burn_placeholder(hotkey, base_winner)
            if not resolved:
                continue
            weights[resolved] = weights.get(resolved, 0.0) + place_share(paid_ranks, position, bonus_wins, rule)
        # Each Affine task prize is paid to its miner on top of the place shares, even when its place share went to the
        # boss above; pool_split took it out of 1st's share.
        for hotkey, share in split.prizes.items():
            weights[hotkey] = weights.get(hotkey, 0.0) + share
        return weights

    final_round = next((round_result for round_result in tournament_data.rounds if round_result.is_final_round), None)
    if final_round is None:
        return {champion: place_share(1, 1)} if champion else {}

    finalists: list[str] = []
    for task in final_round.tasks:
        for participant in task.participant_scores:
            hotkey = _resolve_burn_placeholder(participant.get("hotkey"), base_winner)
            if hotkey and hotkey not in finalists:
                finalists.append(hotkey)

    paid: list[str] = []
    if champion:
        paid.append(champion)
    paid.extend(hotkey for hotkey in finalists if hotkey != champion)

    if len(paid) > _NO_POSITIONS_FALLBACK_MAX_PAID_RANKS:
        logger.warning(
            f"Boss round resolved {len(paid)} paid participants {paid}; expected "
            f"{_NO_POSITIONS_FALLBACK_MAX_PAID_RANKS}. Paying the top {_NO_POSITIONS_FALLBACK_MAX_PAID_RANKS} by placement."
        )

    total = min(len(paid), _NO_POSITIONS_FALLBACK_MAX_PAID_RANKS)
    return {hotkey: place_share(total, rank, rule=rule) for rank, hotkey in enumerate(paid, start=1)}


def _compute_weights(tournament_type: TournamentType, data: TournamentResultsWithWinners | None) -> dict[str, float]:
    weights = get_boss_round_pair_weights(data)
    logger.info(f"{tournament_type.value} tournament weights: {weights}")
    return weights


# This compression tournament's boss is the previous text champion, seeded from text. The challenger took the
# crown, which would pay that boss 2nd. For this tournament only, the boss is left out and the top three of the
# round-3 standings are paid in order. Later tournaments are unchanged.
_QUANT_PLACEMENT_OVERRIDES: dict[str, tuple[str, str, str]] = {
    "tourn_552dac324b78e7bf_20261123": (
        "5CRjufiW2ypoSeNv6Hf4snpL4TKzPtk4PsjQxdZ3V5kiXhDE",
        "5DPBiMEcX4HGG541hdofZHKixuKbVEqFGCC6r2Z3b4LPsReP",
        "5CUkrcTz1rDZDbTcMQinrjdGQi8SYcPXBbbZ2PXEtjkRQdxZ",
    ),
}


def _apply_quant_placement_override(data: TournamentResultsWithWinners | None) -> TournamentResultsWithWinners | None:
    """Replace the paid places of a tournament in _QUANT_PLACEMENT_OVERRIDES once its stored winner is the override's 1st.

    Before completion, or with any other winner, the stored placements are used unchanged. A tournament with an entry is
    paid the base place shares either way: its stored boss head-to-heads earn no bonus.
    """
    if data is None or data.tournament_id not in _QUANT_PLACEMENT_OVERRIDES:
        return data
    data = data.model_copy(update={"boss_head_to_heads": []})
    placed = _QUANT_PLACEMENT_OVERRIDES[data.tournament_id]
    if data.winner_hotkey != placed[0]:
        logger.warning(
            f"Tournament {data.tournament_id}: stored winner {data.winner_hotkey} is not the override's {placed[0]}; "
            f"placement override not applied"
        )
        return data
    positions = {hotkey: position for position, hotkey in enumerate(placed, start=1)}
    logger.info(f"Tournament {data.tournament_id}: boss left out of the paid places; paid places {positions}")
    return data.model_copy(update={"final_positions": positions})


def get_tournament_weights_from_data(
    text_tournament_data: TournamentResultsWithWinners | None,
    image_tournament_data: TournamentResultsWithWinners | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Get tournament weights keeping text and image tournaments separate."""
    text_weights = _compute_weights(TournamentType.TEXT, text_tournament_data)
    image_weights = _compute_weights(TournamentType.IMAGE, image_tournament_data)
    return text_weights, image_weights


def get_quant_tournament_weights_from_data(quant_tournament_data: TournamentResultsWithWinners | None) -> dict[str, float]:
    """Rank weights for the quant tournament's paid positions, on the same ladder as text and image."""
    return _compute_weights(TournamentType.QUANT, _apply_quant_placement_override(quant_tournament_data))


def get_cascade_tournament_weights_from_data(cascade_tournament_data: CascadeTournamentData | None) -> dict[str, float]:
    """Each paid hotkey's fraction of the Cascade pool, from the payout rows of the latest completed Cascade tournament.

    A row's amount is its share of miner emissions, recorded as the place share times final.SIDE_PRIZE_SHARE
    (= cts.EMISSION_CASCADE_SHARE), so the fraction of the pool is amount / cts.EMISSION_CASCADE_SHARE: 95/5 between 1st
    and 2nd, plus 2nd's bonus per task won against the boss (final.place_payouts). The pool is burned whole (an empty
    dict) when there is no Cascade tournament or no payout row (no verdict), when the tournament was created before
    cts.EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM (its rows were recorded at another prize share), or when the rows are not a
    valid split (a negative amount, or more than the whole pool). What the rows leave, an unfilled place, is burned too."""
    if cascade_tournament_data is None or not cascade_tournament_data.payouts:
        logger.info("Cascade pool: no verdict to pay; the pool is burned")
        return {}
    tournament_id = cascade_tournament_data.tournament_id
    if not created_under_cascade_split(cascade_tournament_data.created_at):
        logger.info(f"Cascade pool: tournament {tournament_id} was created before the Cascade split; the pool is burned")
        return {}
    weights: dict[str, float] = defaultdict(float)
    for payout in cascade_tournament_data.payouts:
        if not math.isfinite(payout.amount) or payout.amount < 0:
            logger.error(f"Cascade pool: tournament {tournament_id} has an invalid payout {payout}; the pool is burned")
            return {}
        weights[payout.hotkey] += payout.amount / cts.EMISSION_CASCADE_SHARE
    total = sum(weights.values())
    if total > 1.0 + cts.WEIGHT_SUM_TOLERANCE:
        logger.error(f"Cascade pool: tournament {tournament_id}'s payouts are {total:.6f} of the pool; the pool is burned")
        return {}
    return dict(weights)
