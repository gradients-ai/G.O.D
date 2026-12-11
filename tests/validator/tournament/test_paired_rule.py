"""The rule parameter of the paired per-example test (thresholds.compare_paired_losses).

NATS_RULE, the default, must reproduce the gate exactly as it was before the rule existed: the expected values below were
captured from that implementation on these seeded vectors. PASS_RATE_RULE is the absolutely scored GRPO task's rule, on
1 - each prompt's mean sample score: no dead zone, no win-rate test, a mean gap of at least one point on the point
estimate and a 99% bootstrap lower bound above zero.
"""

import numpy as np
import pytest

import validator.tournament.constants as t_cst
from validator.tournament.thresholds import NATS_RULE
from validator.tournament.thresholds import PASS_RATE_RULE
from validator.tournament.thresholds import compare_paired_losses
from validator.tournament.thresholds import compare_paired_losses_swapped


def _nats_cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    cases = {}
    rng = np.random.default_rng(11)
    boss = rng.gamma(2.0, 0.5, 400)
    cases["clear_win"] = boss, boss - 0.05 + rng.normal(0, 0.02, 400)
    rng = np.random.default_rng(12)
    boss = rng.gamma(2.0, 0.5, 300)
    cases["noisy_loss"] = boss, boss + rng.normal(0.0, 0.2, 300)
    rng = np.random.default_rng(13)
    boss = rng.gamma(2.0, 2.0, 250)
    cases["high_loss_scaled_bar"] = boss, boss - 0.03 + rng.normal(0, 0.01, 250)
    rng = np.random.default_rng(14)
    boss = rng.uniform(0.0, 0.02, 200)
    cases["saturated_draw"] = boss, boss + rng.uniform(-0.004, 0.004, 200)
    rng = np.random.default_rng(15)
    boss = rng.gamma(2.0, 0.5, 120)
    challenger = boss - 0.2 * (rng.uniform(size=120) < 0.4) + 0.05 * (rng.uniform(size=120) < 0.3)
    challenger[::17] = np.nan
    cases["minority_with_nans"] = boss, challenger
    return cases


_BARS = {"required_win_rate": 0.55, "deadzone_nats": 0.01, "unit": "nats"}
# Captured from compare_paired_losses before the rule parameter existed (deadzone/win-rate/mean-gap keyword defaults).
EXPECTED_NATS = {
    "clear_win": {
        "n_examples": 400, "n_decided": 387, "challenger_example_wins": 387, "boss_example_wins": 0, "win_rate": 1.0,
        "win_rate_lower_bound": 1.0, "mean_gap_nats": 0.04967132282852422, "mean_gap_lower_bound": 0.0473067001841277,
        "challenger_won": True, "is_draw": False,
        "reason": "Challenger won 100.0% of 387 decided examples (bound 100.0%) by 0.0497 nats (bound 0.0473)",
        "required_mean_gap_nats": 0.010316616289846783, **_BARS,
    },
    "noisy_loss": {
        "n_examples": 300, "n_decided": 287, "challenger_example_wins": 143, "boss_example_wins": 144,
        "win_rate": 0.49825783972125437, "win_rate_lower_bound": 0.4305506993006994,
        "mean_gap_nats": 0.0006622062069263716, "mean_gap_lower_bound": -0.025227754237447008, "challenger_won": False,
        "is_draw": False, "reason": "Challenger win rate 49.8% (bound 43.1%) below required 55.0% of 287 decided examples",
        "required_mean_gap_nats": 0.01, **_BARS,
    },
    "high_loss_scaled_bar": {
        "n_examples": 250, "n_decided": 244, "challenger_example_wins": 244, "boss_example_wins": 0, "win_rate": 1.0,
        "win_rate_lower_bound": 1.0, "mean_gap_nats": 0.029526760950441523, "mean_gap_lower_bound": 0.02812274999299874,
        "challenger_won": False, "is_draw": False,
        "reason": "Challenger mean gap 0.0295 nats (bound 0.0281) below required 0.0403 nats",
        "required_mean_gap_nats": 0.04033858794448999, **_BARS,
    },
    "saturated_draw": {
        "n_examples": 200, "n_decided": 0, "challenger_example_wins": 0, "boss_example_wins": 0, "win_rate": 0.0,
        "win_rate_lower_bound": 0.0, "mean_gap_nats": -0.00015962610961369999,
        "mean_gap_lower_bound": -0.0005176586485865363, "challenger_won": False, "is_draw": True,
        "reason": (
            "Draw - all 200 comparable examples fell inside the 0.01 nat dead zone, so the two models are "
            "indistinguishable on this task"
        ),
        "required_mean_gap_nats": 0.01, **_BARS,
    },
    "minority_with_nans": {
        "n_examples": 112, "n_decided": 63, "challenger_example_wins": 48, "boss_example_wins": 15,
        "win_rate": 0.7619047619047619, "win_rate_lower_bound": 0.6307692307692307, "mean_gap_nats": 0.0732142857142857,
        "mean_gap_lower_bound": 0.051785714285714275, "challenger_won": True, "is_draw": False,
        "reason": "Challenger won 76.2% of 63 decided examples (bound 63.1%) by 0.0732 nats (bound 0.0518)",
        "required_mean_gap_nats": 0.010546041644406265, **_BARS,
    },
}  # fmt: skip
EXPECTED_NATS_SWAPPED_CLEAR_WIN = {
    "n_examples": 400, "n_decided": 387, "challenger_example_wins": 0, "boss_example_wins": 387, "win_rate": 0.0,
    "win_rate_lower_bound": 0.0, "mean_gap_nats": -0.04967132282852422, "mean_gap_lower_bound": -0.05205349623746097,
    "challenger_won": False, "is_draw": False,
    "reason": "Challenger win rate 0.0% (bound 0.0%) below required 55.0% of 387 decided examples",
    "required_mean_gap_nats": 0.01, **_BARS,
}  # fmt: skip
EXPECTED_NATS_NOTHING_COMPARABLE = {
    "n_examples": 0, "n_decided": 0, "challenger_example_wins": 0, "boss_example_wins": 0, "win_rate": 0.0,
    "win_rate_lower_bound": 0.0, "mean_gap_nats": 0.0, "mean_gap_lower_bound": 0.0, "challenger_won": False,
    "is_draw": False, "reason": "No comparable examples between the two vectors", "required_mean_gap_nats": 0.01, **_BARS,
}  # fmt: skip


class TestNatsRuleReproducesTheGate:
    @pytest.mark.parametrize("name", sorted(EXPECTED_NATS))
    def test_the_default_and_the_explicit_rule_match_the_recorded_results(self, name):
        boss, challenger = _nats_cases()[name]

        assert compare_paired_losses(list(boss), list(challenger)).model_dump() == EXPECTED_NATS[name]
        assert compare_paired_losses(list(boss), list(challenger), rule=NATS_RULE).model_dump() == EXPECTED_NATS[name]

    def test_the_swapped_gate_matches_the_recorded_result(self):
        boss, challenger = _nats_cases()["clear_win"]

        assert compare_paired_losses_swapped(list(boss), list(challenger)).model_dump() == EXPECTED_NATS_SWAPPED_CLEAR_WIN

    def test_nothing_comparable_matches_the_recorded_result(self):
        assert compare_paired_losses([float("nan")] * 5, [0.1] * 5).model_dump() == EXPECTED_NATS_NOTHING_COMPARABLE

    def test_it_is_the_boss_round_constants(self):
        assert NATS_RULE.deadzone == t_cst.BOSS_ROUND_TIE_DEADZONE_NATS
        assert NATS_RULE.min_win_rate == t_cst.BOSS_ROUND_MIN_WIN_RATE
        assert NATS_RULE.min_mean_gap == t_cst.BOSS_ROUND_MIN_MEAN_GAP_NATS
        assert NATS_RULE.confidence == t_cst.BOSS_ROUND_BOOTSTRAP_CONFIDENCE
        assert NATS_RULE.gap_floor_scales_with_boss_mean and NATS_RULE.mean_gap_test == "lower_bound_at_least_floor"


def _prompt_scores(n: int = 1000, seed: int = 0) -> np.ndarray:
    """Per-prompt mean of 4 sample scores in [0, 1]."""
    return np.random.default_rng(seed).binomial(4, 0.5, n) / 4.0


def _pass_rate(boss_scores, challenger_scores, **kwargs):
    """The comparison on 1 - per-prompt score, as an absolutely scored GRPO task stores it."""
    boss, challenger = 1.0 - np.asarray(boss_scores), 1.0 - np.asarray(challenger_scores)
    return compare_paired_losses(list(boss), list(challenger), rule=PASS_RATE_RULE, **kwargs)


def _with_gap(gap: float, spread: float, n: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Boss and challenger per-prompt scores whose per-prompt gap is exactly mean ``gap`` with standard deviation ``spread``."""
    boss = np.full(n, 0.5)
    noise = np.random.default_rng(seed).normal(0.0, 1.0, n)
    noise = (noise - noise.mean()) / noise.std()
    return boss, boss + gap + spread * noise


class TestPassRateRule:
    def test_it_is_the_grpo_crown_constants(self):
        assert PASS_RATE_RULE.deadzone == 0.0
        assert PASS_RATE_RULE.min_win_rate is None
        assert PASS_RATE_RULE.min_mean_gap == t_cst.GRPO_CROWN_MIN_MEAN_GAP
        assert PASS_RATE_RULE.confidence == t_cst.GRPO_CROWN_BOOTSTRAP_CONFIDENCE
        assert not PASS_RATE_RULE.gap_floor_scales_with_boss_mean
        assert PASS_RATE_RULE.mean_gap_test == "point_at_least_floor_and_bound_positive"

    def test_wins_at_three_points_with_a_tight_spread(self):
        result = _pass_rate(*_with_gap(0.03, 0.05))

        assert result.challenger_won and not result.is_draw
        assert result.mean_gap_nats == pytest.approx(0.03) and result.mean_gap_lower_bound > 0
        assert result.unit == "pass_rate" and "points" in result.reason and "nats" not in result.reason

    @pytest.mark.parametrize("spread", [0.0, 0.01, 0.3])
    def test_half_a_point_never_wins_whatever_the_bound(self, spread):
        result = _pass_rate(*_with_gap(0.005, spread))

        assert not result.challenger_won
        assert "below required 1.00 points" in result.reason

    def test_two_points_with_a_bound_below_zero_does_not_win(self):
        result = _pass_rate(*_with_gap(0.02, 0.4, n=200))

        assert result.mean_gap_nats == pytest.approx(0.02) and result.mean_gap_lower_bound < 0
        assert not result.challenger_won and "not above zero" in result.reason

    @pytest.mark.parametrize("boss_score", [0.06, 0.07, 0.37, 0.5])  # 0.06 and 0.07 compute a gap a hair under 0.01
    def test_exactly_one_point_with_a_positive_bound_wins(self, boss_score):
        boss = np.full(400, boss_score)
        result = _pass_rate(boss, boss + 0.01)

        assert result.mean_gap_lower_bound > 0
        assert result.challenger_won, result.reason

    def test_there_is_no_win_rate_test(self):
        # Ahead on a minority of prompts (30%) but by enough to clear the gap and the bound.
        boss = np.full(1000, 0.5)
        challenger = boss.copy()
        challenger[:300] += 0.25
        challenger[300:500] -= 0.05

        result = _pass_rate(boss, challenger)

        assert result.win_rate < 0.65 and result.challenger_example_wins == 300
        assert result.challenger_won and result.required_win_rate == 0.0

    def test_there_is_no_dead_zone(self):
        boss = np.full(1000, 0.5)
        result = _pass_rate(boss, boss + 0.0025)  # a quarter of a point on every prompt is decided

        assert result.deadzone_nats == 0.0 and result.n_decided == 1000 and result.challenger_example_wins == 1000

    def test_the_floor_does_not_scale_with_the_boss(self):
        boss = np.full(500, 0.02)  # a per-prompt loss vector near 1, where a scaled floor would be about 1% of 0.98
        result = compare_paired_losses(list(1 - boss), list(1 - boss - 0.01), rule=PASS_RATE_RULE)

        assert result.required_mean_gap_nats == t_cst.GRPO_CROWN_MIN_MEAN_GAP and result.challenger_won

    def test_every_gap_exactly_zero_is_a_draw_and_not_won_by_either_side(self):
        scores = _prompt_scores()
        forward = _pass_rate(scores, scores)
        swapped = compare_paired_losses_swapped(list(1 - scores), list(1 - scores), rule=PASS_RATE_RULE)

        for result in (forward, swapped):
            assert result.is_draw and not result.challenger_won
            assert result.reason.startswith("Draw - both models scored the same on all 1000 comparable prompts")

    def test_it_is_deterministic_for_the_fixed_seed(self):
        boss, challenger = _with_gap(0.012, 0.3)
        runs = [_pass_rate(boss, challenger).model_dump() for _ in range(3)]

        assert runs[0] == runs[1] == runs[2]

    def test_the_swapped_test_is_the_boss_passing_the_same_rule(self):
        boss, challenger = _with_gap(-0.03, 0.05)

        forward = _pass_rate(boss, challenger)
        swapped = compare_paired_losses_swapped(list(1 - boss), list(1 - challenger), rule=PASS_RATE_RULE)

        assert not forward.challenger_won and swapped.challenger_won and swapped.unit == "pass_rate"

    def test_nothing_comparable_reports_the_rule(self):
        result = compare_paired_losses([float("nan")] * 5, [0.1] * 5, rule=PASS_RATE_RULE)

        assert result.n_examples == 0 and not result.challenger_won
        assert (result.unit, result.deadzone_nats, result.required_win_rate) == ("pass_rate", 0.0, 0.0)
