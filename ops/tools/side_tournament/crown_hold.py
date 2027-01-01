"""Decide a Cascade crown held for human review (validator/side_tournament/final.py, crown_mismatch).

Usage:
    python -m ops.tools.side_tournament.crown_hold show  <tournament_id>
    python -m ops.tools.side_tournament.crown_hold award <tournament_id> <hotkey> [--note TEXT]
    python -m ops.tools.side_tournament.crown_hold deny  <tournament_id> <hotkey> [--note TEXT]

award: the finalist takes the crown; deny: the boss holds. Writes side_final_candidates.gates_passed and gates (the hold's
status and note); the driver records the verdict on its next cycle. Needs DATABASE_URL in .vali.env.
"""

import argparse
import asyncio
import json

import asyncpg

from ops.tools.tournament.code_review import _database_url


async def main() -> None:
    from validator.side_tournament import final

    parser = argparse.ArgumentParser(description="Decide a Cascade crown held for human review.")
    parser.add_argument("command", choices=("show", "award", "deny"))
    parser.add_argument("tournament_id")
    parser.add_argument("hotkey", nargs="?")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    connection = await asyncpg.connect(_database_url())
    try:
        rows = await connection.fetch(
            "SELECT hotkey, gates_passed, gates FROM side_final_candidates WHERE tournament_id = $1", args.tournament_id
        )
        if args.command == "show":
            for row in rows:
                hold = final.gates_view(dict(row)).get("crown_hold")
                print(f"{row['hotkey']}\tgates_passed={row['gates_passed']}\t{json.dumps(hold) if hold else 'no crown hold'}")
            return
        row = next((r for r in rows if r["hotkey"] == args.hotkey), None)
        if row is None:
            raise SystemExit("No final candidate with that tournament and hotkey.")
        passed, view = final.resolve_crown_hold(final.gates_view(dict(row)), args.command == "award", args.note)
        await connection.execute(
            "UPDATE side_final_candidates SET gates_passed = $3, gates = $4::JSONB WHERE tournament_id = $1 AND hotkey = $2",
            args.tournament_id,
            args.hotkey,
            passed,
            json.dumps(view),
        )
        print(f"Crown {'awarded' if passed else 'denied'}; the verdict is recorded on the next driver cycle.")
    finally:
        await connection.close()


if __name__ == "__main__":
    asyncio.run(main())
