"""Conclude or fail a Cascade final that cannot finish (the driver alerts once it runs past its time budget,
validator/side_tournament/driver.py final_stage_hours; the final keeps running, nothing stops it for time).

Usage:
    python -m ops.tools.side_tournament.final_operator show     <tournament_id>
    python -m ops.tools.side_tournament.final_operator conclude <tournament_id>
    python -m ops.tools.side_tournament.final_operator fail     <tournament_id> --reason TEXT

show: the final's state (verdict, finalists, the evaluated ones best first, each candidate's gates and crown hold, and
its live benchmark runs: final.live_benchmark_runs).
conclude: record the verdict from what the final holds now (final.conclude_final_by_operator): the evaluated finalist with
the better mean is the challenger and takes the crown only if its checks passed (week 1: it wins); refused while a crown
hold is pending (decide it with ops.tools.side_tournament.crown_hold) or when no finalist was evaluated (use fail).
fail: record a verdict with no winner and no payout rows (final.fail_final_by_operator): the Cascade pool burns for this
edition and the sitting champion holds.
conclude and fail are both refused while any benchmark run of the final is live (a Runpod shard eval of the tournament
still running, or a live Cascade pod on Lium): a benchmark is never stopped before it is done. Wait for it to finish or
die (the node is then deleted by the validator), then run the command again.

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


async def run(command: str, tournament_id: str, reason: str, db) -> str:
    import validator.db.sql.side_tournament as side_sql
    from validator.side_tournament import final
    from validator.side_tournament import stages

    last_round = max(n for n in stages.CASCADE_ROUND_NUMBERS if n != stages.SIDE_FINAL_ROUND_NUMBER)  # round 2
    last = await side_sql.get_side_round_result(tournament_id, last_round, db)
    finalists = list((last or {}).get("advanced_hotkeys") or [])
    if command == "show":
        return json.dumps(await final.final_state(tournament_id, finalists, db), indent=2, default=str)
    config = SimpleNamespace(psql_db=db)
    try:
        if command == "conclude":
            if not finalists:
                raise final.FinalOperatorError("round 2 has no published advancers: nothing to conclude from, use fail")
            text = await final.conclude_final_by_operator(tournament_id, finalists, config)
        else:
            text = await final.fail_final_by_operator(tournament_id, reason, config)
    except final.FinalOperatorError as error:
        raise SystemExit(f"Not done: {error}") from None
    # The driver's next cycle marks it played out; the human sign-off completes it (publish.await_sign_off).
    return f"{text}\nThe tournament is played out and waits for the sign-off (tb request tournament-complete)."


async def main() -> None:
    from validator.db.database import PSQLDB

    parser = argparse.ArgumentParser(description="Conclude or fail a Cascade final that cannot finish (no live benchmark run).")
    parser.add_argument("command", choices=("show", "conclude", "fail"))
    parser.add_argument("tournament_id")
    parser.add_argument("--reason", default="", help="fail: why the final cannot finish (stored in the verdict)")
    args = parser.parse_args()
    if args.command == "fail" and not args.reason.strip():
        parser.error("fail needs --reason")
    db = PSQLDB(from_env=False, connection_string=_database_url())
    await db.connect()
    try:
        print(await run(args.command, args.tournament_id, args.reason.strip(), db))
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
