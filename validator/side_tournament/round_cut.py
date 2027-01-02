"""The cut of a Cascade round (round 1 keeps 9, round 2 keeps 3: advance.ROUND_KEEP) and the ranking the round's winner
and the final read, from the database.

A model's round score is its mean on the round's test split plus its stored term total (round_terms.term_totals; with
score_terms.round_score that sum is the round's score: round 1 the mean over its 750 questions, the IF test's 300 and
the pooled MCQ items' 450). The ranking is advance.rank: the score, then the test mean, then a draw seeded by the stage
pool's seed (tie_seed). The cut is the top ROUND_KEEP of that ranking: no paired test and no extra questions (decided
2027-01-02). The driver stores every player's terms before the cut (round_terms). A player an operator dropped from the
round (round_terms.drop_player) is not ranked.
"""

import validator.db.sql.side_tournament as side_sql
from validator.side_tournament import advance
from validator.side_tournament import evals
from validator.side_tournament import round_terms
from validator.side_tournament import stages


def _mean(vec: list[float]) -> float:
    return sum(vec) / len(vec) if vec else 0.0


async def tie_seed(tournament_id: str, stage: stages.Stage | str, db) -> str:
    """The seed of a tie draw in a stage's round: the stage pool's seed (one secret of the week, made after the last
    reveal); the tournament id when that pool has no single seed (a legacy or hand-made pool)."""
    rows = await side_sql.get_side_pool(tournament_id, db, stage=stages.as_stage(stage).value)
    seeds = {row.get("seed") for row in rows}
    return str(next(iter(seeds))) if len(seeds) == 1 and None not in seeds else tournament_id


def pooled_items(round_number: int) -> int:
    """The questions a round's pooled terms add to its test split's (round 1: the 450 MCQ items)."""
    return sum(term.items for term in round_terms.round_terms(round_number) if term.pooled)


async def round_scores(tournament_id: str, round_number: int, db) -> tuple[dict[str, float], dict[str, float], int]:
    """(score, test mean, questions): per model with a vector on the round's test split and not dropped, its round score
    (test mean + its stored term total) and its test mean; the questions each score is over."""
    dropped = await round_terms.dropped_players(tournament_id, round_number, db)
    vectors = {h: v for h, v in (await evals.get_round_vectors(tournament_id, round_number, db)).items() if h not in dropped}
    totals = await round_terms.term_totals(tournament_id, round_number, db)
    test_means = {hotkey: _mean(vec) for hotkey, vec in vectors.items()}
    scores = {hotkey: mean + totals.get(hotkey, 0.0) for hotkey, mean in test_means.items()}
    sizes = {len(vec) for vec in vectors.values()}
    return scores, test_means, (max(sizes) if sizes else 0) + pooled_items(round_number)


async def round_ranking(tournament_id: str, round_number: int, db) -> list[str]:
    """Every ranked model of the round, best first (advance.rank)."""
    scores, test_means, _ = await round_scores(tournament_id, round_number, db)
    seed = await tie_seed(tournament_id, stages.stage_of_round(round_number), db)
    return advance.rank(scores, test_means, seed)


async def round_cut(tournament_id: str, round_number: int, db, ignore_hotkeys: frozenset[str] = frozenset()) -> advance.CutResult:
    """The round's cut: the top advance.ROUND_KEEP[round_number] by rank, ignore_hotkeys left out (never cut). An empty
    field gives a result with nobody advanced."""
    keep = advance.ROUND_KEEP[round_number]
    scores, test_means, n_questions = await round_scores(tournament_id, round_number, db)
    scores = {hotkey: score for hotkey, score in scores.items() if hotkey not in ignore_hotkeys}
    if not scores:
        return advance.CutResult(miners=[], advanced=[], keep=keep, n_questions=0, runner_up=None)
    seed = await tie_seed(tournament_id, stages.stage_of_round(round_number), db)
    return advance.cut_round(scores, test_means, keep, seed, n_questions)
