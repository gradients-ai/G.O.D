"""Retry, conclude or fail a Cascade final that cannot finish (the driver alerts once it runs past its time budget,
validator/side_tournament/driver.py final_stage_hours; the final keeps running, nothing stops it for time), or one that is
parked because a benchmark has no result (gates park mode, lium awaiting_benchmarks or a held check: the operators get an
alert). The terms-* commands also act on rounds 1 and 2: a round held because a player's score term cannot be measured.

Usage:
    python -m ops.tools.side_tournament.final_operator show     <tournament_id>
    python -m ops.tools.side_tournament.final_operator conclude <tournament_id>
    python -m ops.tools.side_tournament.final_operator fail     <tournament_id> --reason TEXT
    python -m ops.tools.side_tournament.final_operator drop     <tournament_id> --hotkey HOTKEY --reason TEXT
    python -m ops.tools.side_tournament.final_operator retry    <tournament_id> [--tb2] [--final-evals]
    python -m ops.tools.side_tournament.final_operator shards   <tournament_id>
    python -m ops.tools.side_tournament.final_operator release-shards <tournament_id>
    python -m ops.tools.side_tournament.final_operator terms-show  <tournament_id> [--round N]
    python -m ops.tools.side_tournament.final_operator terms-retry <tournament_id> [--round N] [--hotkey HOTKEY]
    python -m ops.tools.side_tournament.final_operator terms-drop  <tournament_id> [--round N] --hotkey HOTKEY --reason TEXT
        [--force]

show: the final's state (verdict, finalists, the evaluated ones best first by round score, each candidate's crown view
and hold, and its live benchmark runs: final.live_benchmark_runs, the benchmark attempt rows with failures or parked,
and the crown runner's and TB2 verification's status rows).
retry: start the parked benchmarks again (final.retry_final_benchmarks): every failure count and backoff reset, held or
parked crown runs restarted; --tb2 also drops the final's TB2 runs and verifications so TB2 runs again on new rentals
(after a held TB2 verification, too few scored tasks or different tooling). A finalist dropped because its own model
failed its final eval stays out unless --final-evals is given (or no finalist has an evaluated candidate row, the
parked all-failed final): then its final eval is tried again. It also clears the Lium rentals' failed-node
lists (a node that failed for a reason not its own may be rented again); a node whose results were held is never rented
again for that job, and a held crown run's results file is moved aside (held-<time>-results.json) so only fresh results
are checked.
shards: the tournament's running Runpod/Basilica shard rows (final.shard_rows), each marked stale when no live deployment
backs it (its provider listed, the deployment not there and the row not updated for 4 min, or no deployment id and not
updated for 2 h). After deleting a stuck deployment wait a few minutes: a step still polling the shard re-launches it.
release-shards: drop the stale rows only (final.release_stale_shard_rows): their GPUs stop counting against the eval cap
and the final runs those shards again. A row with a live deployment is never touched: delete the deployment first if it
is stuck. A row on a provider that cannot be listed (Basilica or dstack settings missing here) is never stale.
conclude: record the verdict from what the final holds now (final.conclude_final_by_operator): the evaluated finalist with
the best round score is the challenger and takes the crown only if its checks passed (week 1: it wins); refused while a
crown hold is pending (decide it with ops.tools.side_tournament.crown_hold), while an evaluated finalist's score terms are
not stored yet (running, retrying or parked: terms-retry, or terms-drop the finalist) or when no finalist was evaluated
(use fail).
drop: take one finalist out of the final (final.drop_finalist_by_operator), when its final eval keeps failing in a way
not charged to its model (retried for ever, so the final waits) while the others' evals finished: it is out as after its
own failed evals, the final goes on with the others, and conclude then works. A later retry keeps the drop unless
--final-evals is given. Refused for a finalist already evaluated.
fail: record a verdict with no winner and no payout rows (final.fail_final_by_operator): the Cascade pool burns for this
edition and the sitting champion holds.
terms-show, terms-retry, terms-drop: a round's score terms (validator/side_tournament/round_terms.py), --round 1, 2 or 4
(the final, the default). A term eval that fails on our side never counts against the player: it is retried, then
parked, and the round is not cut (the final not ranked) until every player with a test vector has its terms. terms-show
lists the players with stored, dropped and missing terms and the term attempt rows. terms-retry resets the round's term
attempt rows (the held and parked evals start again); with --hotkey it also deletes that player's stored score row, so
its terms are measured again (a term counted 0 for the model's own failure, too). terms-drop takes the player out of the
round (final.drop_term_player_by_operator): out of the cut and the ranking, the round goes on; only a player whose terms
are missing (running, retrying or parked) unless --force. A running step never writes over the drop. Both are refused
once the round is published (the final: a verdict recorded).
conclude, drop, fail, retry, terms-retry and terms-drop are all refused while any benchmark run of the tournament is
live (a Runpod shard eval of the tournament still running, or a live Cascade pod on Lium): a benchmark is never stopped
before it is done. Wait for it to finish or die (the node is then deleted by the validator), then run the command again.

conclude and fail write side_final_verdicts (and side_payouts for conclude) in one transaction. The driver's next cycle
then marks the tournament played out (its winner_hotkey); it stays ACTIVE until the human sign-off
(tb request tournament-complete) completes it, as any Cascade tournament (validator/side_tournament/publish.py). Reads
.vali.env: DATABASE_URL, and LIUM_API_KEY to list the Lium pods (without it none is listed; the validator rents nothing
without it either).
"""

import argparse
import asyncio
import json
from types import SimpleNamespace

from ops.tools.tournament.code_review import _database_url


async def run(
    command: str,
    tournament_id: str,
    reason: str,
    db,
    rerun_tb2: bool = False,
    rerun_final_evals: bool = False,
    hotkey: str = "",
    round_number: int | None = None,
    force: bool = False,
) -> str:
    import validator.db.sql.side_tournament as side_sql
    from validator.side_tournament import final
    from validator.side_tournament import stages

    last_round = max(n for n in stages.CASCADE_ROUND_NUMBERS if n != stages.SIDE_FINAL_ROUND_NUMBER)  # round 2
    last = await side_sql.get_side_round_result(tournament_id, last_round, db)
    finalists = list((last or {}).get("advanced_hotkeys") or [])
    if command == "show":
        return json.dumps(await final.final_state(tournament_id, finalists, db), indent=2, default=str)
    if command == "shards":
        return json.dumps(await final.shard_rows(tournament_id, db), indent=2, default=str)
    if command == "release-shards":
        dropped = await final.release_stale_shard_rows(tournament_id, db)
        return f"{len(dropped)} stale running shard rows dropped" + "".join(
            f"\n  round {r['round_number']} {r['hotkey']} shard {r['shard']} (deployment {r.get('deployment_id')})"
            for r in dropped
        )
    config = SimpleNamespace(psql_db=db)
    if command.startswith("terms-"):
        n = stages.SIDE_FINAL_ROUND_NUMBER if round_number is None else round_number
        try:
            if command == "terms-show":
                return json.dumps(await final.terms_state_for_operator(tournament_id, n, db), indent=2, default=str)
            if command == "terms-retry":
                return await final.retry_terms_by_operator(tournament_id, n, config, hotkey=hotkey)
            return await final.drop_term_player_by_operator(tournament_id, n, hotkey, reason, config, force=force)
        except final.FinalOperatorError as error:
            raise SystemExit(f"Not done: {error}") from None
    if command == "retry":
        try:
            return await final.retry_final_benchmarks(
                tournament_id, config, rerun_tb2=rerun_tb2, rerun_final_evals=rerun_final_evals
            )
        except final.FinalOperatorError as error:
            raise SystemExit(f"Not done: {error}") from None
    try:
        if command == "conclude":
            if not finalists:
                raise final.FinalOperatorError("round 2 has no published advancers: nothing to conclude from, use fail")
            text = await final.conclude_final_by_operator(tournament_id, finalists, config)
        elif command == "drop":
            return await final.drop_finalist_by_operator(tournament_id, finalists, hotkey, reason, config)
        else:
            text = await final.fail_final_by_operator(tournament_id, reason, config)
    except final.FinalOperatorError as error:
        raise SystemExit(f"Not done: {error}") from None
    # The driver's next cycle marks it played out; the human sign-off completes it (publish.await_sign_off).
    return f"{text}\nThe tournament is played out and waits for the sign-off (tb request tournament-complete)."


async def main() -> None:
    from validator.db.database import PSQLDB

    parser = argparse.ArgumentParser(description="Retry, conclude or fail a Cascade final (no live benchmark run).")
    parser.add_argument(
        "command",
        choices=(
            "show", "conclude", "fail", "drop", "retry", "shards", "release-shards", "terms-show", "terms-retry", "terms-drop"
        ),
    )  # fmt: skip
    parser.add_argument("tournament_id")
    parser.add_argument("--reason", default="", help="fail: why the final cannot finish (stored in the verdict); drop: why")
    parser.add_argument("--hotkey", default="", help="drop, terms-drop: the player to take out; terms-retry: to measure again")
    parser.add_argument("--round", type=int, default=None, help="terms-*: the round (1, 2 or 4, the final: the default)")
    parser.add_argument("--force", action="store_true", help="terms-drop: also a player whose terms are stored")
    parser.add_argument("--tb2", action="store_true", help="retry: also run the final's TB2 again (drops its TB2 runs)")
    parser.add_argument(
        "--final-evals", action="store_true", help="retry: also evaluate again a finalist dropped for its own failed final eval"
    )
    args = parser.parse_args()
    if args.command in ("fail", "drop", "terms-drop") and not args.reason.strip():
        parser.error(f"{args.command} needs --reason")
    if args.command in ("drop", "terms-drop") and not args.hotkey.strip():
        parser.error("drop needs --hotkey")
    db = PSQLDB(from_env=False, connection_string=_database_url())
    await db.connect()
    try:
        print(
            await run(
                args.command,
                args.tournament_id,
                args.reason.strip(),
                db,
                rerun_tb2=args.tb2,
                rerun_final_evals=args.final_evals,
                hotkey=args.hotkey.strip(),
                round_number=args.round,
                force=args.force,
            )
        )
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
