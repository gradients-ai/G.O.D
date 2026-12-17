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
TOURNAMENT_PAID_RANKS = 3
# Shares of a type's pool paid to its three places. 2nd and 3rd start on their base share and gain a bonus for each task
# they won head-to-head against the boss (crown.HeadToHeadOutcome.WIN): 2nd over rounds 1-3 and the boss-round tasks it
# played, 3rd over rounds 1-3. Each is capped at its maximum. 1st is paid the rest
# of the pool, so the bonuses come out of 1st and the three shares always sum to 1.0.
# See validator.scoring.tournaments.place_share.
TOURNAMENT_SECOND_PLACE_BASE_SHARE = 0.10
TOURNAMENT_THIRD_PLACE_BASE_SHARE = 0.05
TOURNAMENT_SECOND_PLACE_WIN_BONUS = 0.05
TOURNAMENT_THIRD_PLACE_WIN_BONUS = 0.025
TOURNAMENT_SECOND_PLACE_MAX_SHARE = 0.40  # reached at 6 wins
TOURNAMENT_THIRD_PLACE_MAX_SHARE = 0.125  # reached at 3 wins
# Guaranteed minimum share per tournament type (text / quant / image). Each type always receives at
# least this much of the emission pie; the remainder (EMISSION_FLEX_POOL) is split between the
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
