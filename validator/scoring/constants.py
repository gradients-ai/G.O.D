from datetime import datetime
from datetime import timezone


EMISSION_BURN_HOTKEY = "5GU4Xkd3dCGTU3s8VLcHGc5wsD5M8XyxDca5yDQhYm1mVXFu"

# General miner pool sizes
MIN_IDEAL_NUM_MINERS_IN_POOL = 8

# Evaluation retry limits
MAX_EVAL_ATTEMPTS = 4
MAX_TOURNAMENT_EVAL_ATTEMPTS = 3

# Fixed-track structural pre-check: hub metadata reads are retried in place this many times (backoff doubles
# from the base), then the whole evaluation is re-queued; an unreadable hub is never a scored fail.
STRUCTURAL_CHECK_READ_ATTEMPTS = 3
STRUCTURAL_CHECK_READ_BACKOFF_SECONDS = 5.0

# Task scoring
SCORE_PENALTY = -1
FIRST_PLACE_SCORE = 3

# Freeform quant penalty, all pinned per task at creation (QuantFreeformRawTask) so retuning here never moves an old
# task. An entry's level is measured against the UNCOMPRESSED same-SKU bf16 reference loss of the input model, which is
# never compressed and never competes: the extra loss in nats per token (test_loss - reference_loss) for a nats task, the
# ratio test_loss / reference_loss for a ratio task. Its effective size is
# total_bytes x exp(QUANT_PENALTY_CURVATURE x max(0, extra - QUANT_PENALTY_KNEE)^2), lowest wins; above QUANT_BAR_CAP the entry
# is out (ranks after every under-cap entry, closest first). A ratio task reads the same three numbers as the excess over 1
# of the ratio. A task with NULL knee/curvature keeps the cliff at its bar_cap.
QUANT_PENALTY_KNEE = 0.04
QUANT_PENALTY_CURVATURE = 2500.0
QUANT_BAR_CAP = 0.08
# Nats tournaments draw each freeform task's budget (nats per token) from these steps; one task of every tournament takes 0.
# The out line is QUANT_NATS_CAP_MULTIPLE x the budget, or QUANT_NATS_ZERO_BUDGET_CAP for a budget of 0 (nothing free, so the
# smallest loss costs, but measurement noise is cheap). The curvature is set so an entry at the out line pays ln P = QUANT_NATS_LN_PENALTY_AT_CAP,
# as the fixed 0.04 / 0.08 / 2500 rule does.
QUANT_NATS_BUDGET_CHOICES = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)
QUANT_NATS_CAP_MULTIPLE = 2.0
QUANT_NATS_ZERO_BUDGET_CAP = 0.01
QUANT_NATS_LN_PENALTY_AT_CAP = 4.0
# A nats tournament created at or after this instant draws its freeform budgets; an earlier one keeps 0.04 / 0.08 on every
# task, so a tournament running when the draw is deployed never mixes the two. Remove once those tournaments completed.
QUANT_NATS_SAMPLED_BUDGET_EFFECTIVE_FROM = datetime(2026, 12, 19, tzinfo=timezone.utc)
# A tournament created at or after this instant sets its freeform tasks in nats, an earlier one in ratio; a tournament
# never mixes the two rules. Remove the gate once the last ratio tournament has completed.
QUANT_NATS_BUDGET_EFFECTIVE_FROM = datetime(2026, 12, 14, tzinfo=timezone.utc)

# PvP and individual environment scoring
INDIVIDUAL_WIN_MARGIN = 0.015
PVP_ENV_WIN_POINTS = 3
PVP_ENV_DRAW_POINTS = 1
PVP_ENV_LOSS_POINTS = 0
PVP_WIN_PCT_THRESHOLD = 0.60
# Env win-rate -> reported performance-difference mapping (analytics only).
PVP_PERF_DIFF_SLOPE = 0.125
PVP_PERF_DIFF_AT_THRESHOLD = 0.10

# Tournament score and weight distribution
TOURNAMENT_PARTICIPATION_WEIGHT = 0.0001
# A node weight vector further than this from the sum it must have is refused
# (weights.get_node_weights_from_tournament_audit_data). It only absorbs float rounding: it is far below one participation
# weight, and unpaid participation weights are accounted for exactly.
WEIGHT_SUM_TOLERANCE = 1e-6
# Emission split and place shares from this instant on (2026-12-21 00:00 UTC, the Monday the first tournaments under them
# open). Nothing switches on the deploy date:
# - Pools: the fixed split below is paid once BOTH the latest completed text tournament and the latest completed
#   compression tournament were created at or after this instant (validator.scoring.emission_balance.fixed_split_active).
#   Until then the minimums, the flex pool and the image pool are paid exactly as before.
# - Place shares: a tournament created at or after this instant is paid the shares below, an earlier one the LEGACY_
#   shares for as long as it is paid (validator.scoring.tournaments.place_share_rule).
# Remove the gate, the LEGACY_ place shares and the balancer once no tournament created before it is paid.
EMISSION_SPLIT_EFFECTIVE_FROM = datetime(2026, 12, 21, tzinfo=timezone.utc)

# The split with a Cascade pool (decision of 2027-01-01, WanderingWeights) from this instant on (2027-01-18 00:00 UTC, a
# Monday). It is switched like the fixed split above: it is paid once BOTH the latest completed text tournament and the
# latest completed compression tournament were created at or after this instant
# (validator.scoring.emission_balance.cascade_split_active). Until then the fixed split of 2026-12-21 (PRE_CASCADE_ below)
# is paid and the Cascade pays nothing. Remove the gate and the PRE_CASCADE_ shares once no tournament created before it
# is paid.
EMISSION_CASCADE_SPLIT_EFFECTIVE_FROM = datetime(2027, 1, 18, tzinfo=timezone.utc)

# Fixed share of miner emissions per tournament type once the Cascade switch is on. Participation moves nothing. The
# Cascade pool is paid by the payout rows of the latest completed Cascade tournament (side_payouts); with no verdict, or
# with a Cascade tournament created before the switch, it is burned. The rest, EMISSION_BURN_SHARE, is burned: it is paid
# to EMISSION_BURN_HOTKEY with the undistributed weight. WanderingWeights, 2027-01-02: a starting point, expected to rise
# over time (the burn falls as it does).
EMISSION_TEXT_SHARE = 0.325
EMISSION_QUANT_SHARE = 0.25
EMISSION_IMAGE_SHARE = 0.0  # image tournaments are paused (validator.tournament.constants.PAUSED_TOURNAMENT_TYPES)
EMISSION_CASCADE_SHARE = 0.225
EMISSION_BURN_SHARE = round(
    1.0 - (EMISSION_TEXT_SHARE + EMISSION_QUANT_SHARE + EMISSION_IMAGE_SHARE + EMISSION_CASCADE_SHARE), 12
)  # 0.2

# The fixed split paid from EMISSION_SPLIT_EFFECTIVE_FROM until the Cascade switch is on. No Cascade pool.
PRE_CASCADE_EMISSION_TEXT_SHARE = 0.375
PRE_CASCADE_EMISSION_QUANT_SHARE = 0.325
PRE_CASCADE_EMISSION_IMAGE_SHARE = 0.0
PRE_CASCADE_EMISSION_BURN_SHARE = 1.0 - (
    PRE_CASCADE_EMISSION_TEXT_SHARE + PRE_CASCADE_EMISSION_QUANT_SHARE + PRE_CASCADE_EMISSION_IMAGE_SHARE
)  # 0.30

# Shares of a type's pool paid to its places, for a tournament created at or after EMISSION_SPLIT_EFFECTIVE_FROM. Two
# places are paid. 2nd starts on its base share and gains a bonus for each task it won head-to-head against the boss
# (crown.HeadToHeadOutcome.WIN) over rounds 1-3 and the boss-round tasks it played, capped at its maximum. 1st is paid
# the rest of the pool, so the bonus comes out of 1st and the shares always sum to 1.0. 3rd place is not paid as a place.
# See validator.scoring.tournaments.place_share.
TOURNAMENT_PAID_RANKS = 2
TOURNAMENT_SECOND_PLACE_BASE_SHARE = 0.05
TOURNAMENT_SECOND_PLACE_WIN_BONUS = 0.05
TOURNAMENT_SECOND_PLACE_MAX_SHARE = 0.25  # reached at 4 wins
# The Affine task prize, under the same place shares: on each Affine task (validator.tournament.affine_tasks), the miner
# with the best score on it among the miners other than the boss is paid this share if it won its head-to-head against
# the boss on that task, whatever place it holds other than 1st. It comes out of 1st and is paid on top of any place
# share, 2nd's maximum included. A win on an Affine task earns no win bonus for 2nd. A prize won by 1st changes nothing.
# It is decided at completion and stored on the head-to-heads: rows stored before it existed hold both flags False and
# pay as before. See validator.scoring.tournaments.pool_split.
TOURNAMENT_AFFINE_TASK_PRIZE_SHARE = 0.10

# Place shares of a tournament created before EMISSION_SPLIT_EFFECTIVE_FROM: three places are paid, 3rd with its own base
# share, bonus (wins over rounds 1-3) and maximum. There is no Affine task prize: a win on an Affine task is a win like any
# other.
LEGACY_TOURNAMENT_PAID_RANKS = 3
LEGACY_TOURNAMENT_SECOND_PLACE_BASE_SHARE = 0.10
LEGACY_TOURNAMENT_THIRD_PLACE_BASE_SHARE = 0.05
LEGACY_TOURNAMENT_SECOND_PLACE_WIN_BONUS = 0.05
LEGACY_TOURNAMENT_THIRD_PLACE_WIN_BONUS = 0.025
LEGACY_TOURNAMENT_SECOND_PLACE_MAX_SHARE = 0.40  # reached at 6 wins
LEGACY_TOURNAMENT_THIRD_PLACE_MAX_SHARE = 0.125  # reached at 3 wins

# The split paid until the switch above. Guaranteed minimum share per tournament type (text / quant / image). Each type
# always receives at least this much of the emission pie; the remainder (EMISSION_FLEX_POOL) is split between the
# types by participation. Also the fallback split's floor when a type has no completed history.
TOURNAMENT_TEXT_WEIGHT = 0.225
TOURNAMENT_QUANT_WEIGHT = 0.175
TOURNAMENT_IMAGE_WEIGHT = 0.155
EMISSION_FLEX_POOL = 1.0 - (TOURNAMENT_TEXT_WEIGHT + TOURNAMENT_QUANT_WEIGHT + TOURNAMENT_IMAGE_WEIGHT)  # 0.445

# Upper bound of any single tournament type's pool: its minimum plus the whole flex pool, i.e. the
# most participation alone can ever hand it. The dynamic base always lies within [minimum, this].
MAX_TEXT_TOURNAMENT_WEIGHT = TOURNAMENT_TEXT_WEIGHT + EMISSION_FLEX_POOL  # 0.67
MAX_QUANT_TOURNAMENT_WEIGHT = TOURNAMENT_QUANT_WEIGHT + EMISSION_FLEX_POOL  # 0.62
MAX_IMAGE_TOURNAMENT_WEIGHT = TOURNAMENT_IMAGE_WEIGHT + EMISSION_FLEX_POOL  # 0.60

# Participation-driven auto-balancer for the flex pool. Each cycle the flex pool is split from the
# rolling contender counts of the last N completed tournaments of each type (a contender
# ranked above the boss in round 1; see emission_balance.tournament_contenders), on raw counts: a type with more
# contenders cedes flex toward one with fewer. Minimums are never touched. See validator.scoring.emission_balance.
EMISSION_BALANCE_ALPHA = 1.25            # rate of change: 0 = flex split equally, higher = sharper reaction
EMISSION_BALANCE_ROLLING_WINDOW = 4      # last N completed tournaments of each type, the latest included
EMISSION_MIN_ENTRANTS_FOR_BALANCE = 3    # ignore degenerate tournaments below this contender count
EMISSION_CONTENDER_SCAN_LIMIT = 12       # completed tournaments of a type looked at to fill the window

# Burn and emission weight dynamics
BURN_REDUCTION_RATE = 5.0
MAX_BURN_REDUCTION = 0.8
SECONDS_PER_DAY = 86400.0

ALPHA_PER_SECOND = 1.0 / 12.0
MINER_ALPHA_SHARE = 0.41
DAILY_ALPHA_TO_MINERS = ALPHA_PER_SECOND * SECONDS_PER_DAY * MINER_ALPHA_SHARE
