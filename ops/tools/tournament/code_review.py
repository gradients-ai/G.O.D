"""Resolve a round-2 challenger code review.

Usage:
    python -m ops.tools.tournament.code_review agree <tournament_id> <hotkey>
    python -m ops.tools.tournament.code_review skip  <tournament_id> <hotkey>
    python -m ops.tools.tournament.code_review show  <tournament_id>
    python -m ops.tools.tournament.code_review --side agree|skip|show ...   (affine answers side tournament entrants)
    python -m ops.tools.tournament.code_review check <repo> [--commit SHA] [--type affine_answers]

`check` runs the review on one repository with the rules of that tournament type (default affine_answers, the side
rules) and prints the verdict; it needs the LLM key and writes nothing to the database.
"""

import argparse
import asyncio
import os
from pathlib import Path

import asyncpg
from dotenv import load_dotenv

from core.models.tournament_models import TournamentType


REPO_ROOT = Path(__file__).resolve().parents[3]


def _database_url() -> str:
    load_dotenv(REPO_ROOT / ".vali.env", override=False)
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit(f"DATABASE_URL was not found in {REPO_ROOT / '.vali.env'}")
    return database_url


async def check(repo: str, commit: str | None, tournament_type: str) -> None:
    from validator.infrastructure.challenger_code_review import review_challenger_code
    from validator.tournament.models import TournamentParticipant

    participant = TournamentParticipant(
        tournament_id="manual-check",
        hotkey="manual-check",
        training_repo=repo,
        training_commit_hash=commit,
        github_token=os.getenv("GITHUB_TOKEN"),
    )
    verdict = await review_challenger_code(participant, tournament_type)
    print(verdict.model_dump_json(indent=2))


async def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve a round-2 challenger code review.")
    parser.add_argument("--side", action="store_true", help="act on affine answers side tournament entrants")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("agree", "skip"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("tournament_id")
        subparser.add_argument("hotkey")
    show = subparsers.add_parser("show")
    show.add_argument("tournament_id")
    manual = subparsers.add_parser("check")
    manual.add_argument("repo")
    manual.add_argument("--commit")
    manual.add_argument(
        "--type",
        dest="tournament_type",
        default=TournamentType.AFFINE_ANSWERS.value,
        choices=[member.value for member in TournamentType],
    )
    args = parser.parse_args()

    if args.command == "check":
        await check(args.repo, args.commit, args.tournament_type)
        return

    table = "side_submissions" if args.side else "tournament_participants"
    connection = await asyncpg.connect(_database_url())
    try:
        if args.command == "show":
            rows = await connection.fetch(
                f"""
                SELECT hotkey, code_review{", code_review_reason" if args.side else ""}
                FROM {table}
                WHERE tournament_id = $1 AND code_review IS NOT NULL
                ORDER BY hotkey
                """,
                args.tournament_id,
            )
            if not rows:
                print("no round-2 code reviews")
                return
            for row in rows:
                print("\t".join(str(value) for value in row.values()))
            return

        status = "accepted" if args.command == "agree" else "rejected"
        # pending = Claude flagged cheat; needs_review = unresolved/opaque deps; error = review crash
        reviewable_statuses = (
            ["pending", "needs_review"] if args.command == "agree" else ["pending", "needs_review", "error"]
        )
        result = await connection.execute(
            f"""
            UPDATE {table}
            SET code_review = $3
            WHERE tournament_id = $1 AND hotkey = $2 AND code_review = ANY($4::text[])
            """,
            args.tournament_id,
            args.hotkey,
            status,
            reviewable_statuses,
        )
        if result != "UPDATE 1":
            raise SystemExit("No pending/needs_review code review matched that tournament and hotkey.")
        print(f"Code review marked {status}. The tournament resumes on the next validator cycle.")
    finally:
        await connection.close()


if __name__ == "__main__":
    asyncio.run(main())
