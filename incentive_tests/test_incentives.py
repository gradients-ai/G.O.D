"""Incentive tests for Gradients (SN56), run on THIS repository's own scoring code (validator/scoring/), unmodified.

Added by Incentive CI (https://github.com/swiftbotlabs/incentive-ci). The workflow .github/workflows/incentive-ci.yml runs them on
every pull request: a change to the place ladder that pays a cheat, breaks the pool's arithmetic or lets a place outside the paid
ranks earn turns the check red. Locally:

  pip install "incentive-ci @ git+https://github.com/swiftbotlabs/incentive-ci@v0.4.9" pydantic
  incentive-ci run incentive_tests -o addopts=

One module is stubbed, `minio`, which the import chain pulls in for an object store client this path never calls; apart from that
validator/scoring/tournaments.py needs pydantic and the standard library. The numbers below are this repository's own: 0.85 / 0.10 / 0.05 are the base shares its tests/validator/scoring/
test_tournament_pools.py names, and the caps come from validator/scoring/constants.py.
"""
import os

import pytest

pytest.importorskip("incentive_ci", reason="optional: pip install incentive-ci")

from incentive_ci.adapters.gradients_real import GradientsReal, load_gradients  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
SN = GradientsReal(load_gradients(ROOT))                             # this repository's own scoring code, unmodified
RULES = SN.rules()
CURRENT, LEGACY = RULES["current"], RULES["legacy"]


def test_the_base_shares_are_what_the_repositorys_own_tests_say():
    split = SN.pool_split(3, rule=LEGACY)
    assert (split["first"], split["second"], split["third"]) == pytest.approx((0.85, 0.10, 0.05))


def test_a_pool_always_adds_up():
    for paid in (1, 2, 3):
        for wins in (0, 1, 4, 9):
            for rule in (CURRENT, LEGACY):
                split = SN.pool_split(paid, SN.bonus_wins(second=wins, third=wins), rule)
                total = split["first"] + split["second"] + split["third"] + sum(split["prizes"].values())
                assert total == pytest.approx(1.0, abs=1e-12), f"{paid=} {wins=}"


def test_second_places_bonus_stays_under_its_cap():
    assert SN.pool_split(2, SN.bonus_wins(second=99), CURRENT)["second"] == pytest.approx(CURRENT.second_max)


def test_the_prizes_never_make_first_negative():
    split = SN.pool_split(2, SN.bonus_wins(second=4, affine_prizes={"x": 50}), CURRENT)
    assert split["first"] >= 0.0
    assert split["first"] + split["second"] + sum(split["prizes"].values()) == pytest.approx(1.0)


def test_a_place_outside_the_paid_ranks_earns_nothing():
    weights = SN.tournament_weights({"a": 1, "b": 2, "c": 3, "d": 9}, rule=CURRENT)
    assert "d" not in weights
    assert sum(weights.values()) == pytest.approx(1.0)


def test_a_hotkey_holding_two_positions_is_paid_both_of_them():
    """The comment at tournaments.py L659-665 records the bug this guards: summing by hotkey, never deduplicating and reindexing.

    With the runner-up's share sent to the boss, who is also the champion, one hotkey holds both paid places and is paid both
    shares: 0.90 + 0.10 under the legacy rule, which is the whole pool. Deduplicating and reindexing would pay it 0.90 and move
    the next entrant up."""
    two = SN.tournament_weights({"champ": 1, "runner_up": 2}, rule=LEGACY, champion="champ", shares_to_boss=(2,))
    assert two["champ"] == pytest.approx(1.0)
    assert "runner_up" not in two


def test_winning_still_pays_more_than_coming_second():
    """A champion is not paid its own Affine prizes, so enough of them in one tournament would make second place worth more. This
    fails the day a change to the ladder makes that reachable."""
    champion = SN.pool_split(2, SN.bonus_wins(), CURRENT)["first"]
    for k in range(0, 8):
        split = SN.pool_split(2, SN.bonus_wins(second=4, affine_prizes={"me": k}), CURRENT)
        assert split["second"] + split["prizes"].get("me", 0.0) <= champion + 1e-9, f"second pays more at {k} prizes"
