"""Resolve a round-2 challenger code review.

Usage:
    python -m ops.tools.tournament.code_review agree <tournament_id> <hotkey>
    python -m ops.tools.tournament.code_review skip  <tournament_id> <hotkey>
    python -m ops.tools.tournament.code_review show  <tournament_id>
    python -m ops.tools.tournament.code_review --side agree|skip|show ...   (Cascade tournament entrants)
    python -m ops.tools.tournament.code_review --side --round <n> agree|skip|show ...   (a cascade round's stage commit)
    python -m ops.tools.tournament.code_review check <repo> [--commit SHA] [--type cascade]

`check` runs the review on one repository with the rules of that tournament type (default cascade, the side
rules) and prints the verdict; it needs the LLM key and writes nothing to the database.

--side --round <n> acts on the review of the commit that round's stage trains from (round 1 IF, round 2 maths, round 4
the final's code; side_submission_answers). A review belongs to a commit: agree or skip resolves every held review of the
same miner and commit, the entry's and every stage's (--side without --round does the same from the entry's commit).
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


# pending = Claude flagged cheat; needs_review = unresolved/opaque deps (or a copy check hold); error = review crash
REVIEWABLE = {"agree": ("pending", "needs_review"), "skip": ("pending", "needs_review", "error")}
RESOLVED = {"agree": "accepted", "skip": "rejected"}


def side_stage_of_round(parser: argparse.ArgumentParser, round_number: int) -> str:
    from validator.side_tournament import stages

    try:
        return stages.stage_of_round(round_number).value
    except stages.UnknownStageError as e:
        parser.error(str(e))


async def show_side(connection, tournament_id: str, stage: str | None) -> None:
    if stage is None:
        rows = await connection.fetch(
            """
            SELECT hotkey, code_review, code_review_reason FROM side_submissions
            WHERE tournament_id = $1 AND code_review IS NOT NULL ORDER BY hotkey
            """,
            tournament_id,
        )
    else:
        rows = await connection.fetch(
            """
            SELECT hotkey, stage, code_review_commit, code_review, code_review_reason FROM side_submission_answers
            WHERE tournament_id = $1 AND stage = $2 AND code_review IS NOT NULL ORDER BY hotkey
            """,
            tournament_id,
            stage,
        )
    if not rows:
        print("no side code reviews" if stage is None else f"no {stage} stage code reviews")
        return
    for row in rows:
        print("\t".join(str(value) for value in row.values()))


async def resolve_side(connection, tournament_id: str, hotkey: str, command: str, stage: str | None) -> str:
    """Resolve a held side review and every other held review of the same miner and commit. Returns the message."""
    status, reviewable = RESOLVED[command], list(REVIEWABLE[command])
    async with connection.transaction():
        if stage is None:
            commit = await connection.fetchval(
                """
                SELECT commit_hash FROM side_submissions
                WHERE tournament_id = $1 AND hotkey = $2 AND code_review = ANY($3::text[])
                """,
                tournament_id,
                hotkey,
                reviewable,
            )
            found = commit is not None
        else:
            row = await connection.fetchrow(
                """
                SELECT code_review_commit FROM side_submission_answers
                WHERE tournament_id = $1 AND hotkey = $2 AND stage = $3 AND code_review = ANY($4::text[])
                """,
                tournament_id,
                hotkey,
                stage,
                reviewable,
            )
            found, commit = row is not None, row["code_review_commit"] if row is not None else None
        if not found:
            raise SystemExit("No pending/needs_review code review matched that tournament, hotkey and round.")
        if stage is not None:
            await connection.execute(
                """
                UPDATE side_submission_answers SET code_review = $4
                WHERE tournament_id = $1 AND hotkey = $2 AND stage = $3 AND code_review = ANY($5::text[])
                """,
                tournament_id,
                hotkey,
                stage,
                status,
                reviewable,
            )
        stages_done = await connection.fetch(
            """
            UPDATE side_submission_answers SET code_review = $4
            WHERE tournament_id = $1 AND hotkey = $2 AND code_review_commit = $3 AND code_review = ANY($5::text[])
            RETURNING stage
            """,
            tournament_id,
            hotkey,
            commit,
            status,
            reviewable,
        )
        # From a stage, the entry's copy check or benchmark scan hold (needs_review, "copy check: ...", "benchmark scan: ...")
        # is not a review of the commit and stays.
        entry = await connection.execute(
            """
            UPDATE side_submissions SET code_review = $4
            WHERE tournament_id = $1 AND hotkey = $2 AND commit_hash = $3 AND code_review = ANY($5::text[])
              AND (NOT $6 OR (COALESCE(code_review_reason, '') NOT LIKE '%copy check:%'
                              AND COALESCE(code_review_reason, '') NOT LIKE 'benchmark scan:%'))
            """,
            tournament_id,
            hotkey,
            commit,
            status,
            reviewable,
            stage is not None,
        )
    covered = sorted({row["stage"] for row in stages_done} | ({stage} if stage else set()))
    where = ", ".join(filter(None, ["the entry" if entry == "UPDATE 1" else "", *(f"the {s} stage" for s in covered)]))
    return f"Code review marked {status} for {where} (commit {(commit or '')[:12]}). The tournament resumes on the next cycle."


async def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve a round-2 challenger code review.")
    parser.add_argument("--side", action="store_true", help="act on Cascade tournament entrants")
    parser.add_argument(
        "--round",
        dest="round_number",
        type=int,
        help="with --side: the cascade round whose stage commit is resolved (1 IF, 2 maths, 4 the final's code)",
    )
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
        default=TournamentType.CASCADE.value,
        choices=[member.value for member in TournamentType],
    )
    args = parser.parse_args()

    if args.command == "check":
        await check(args.repo, args.commit, args.tournament_type)
        return
    if args.round_number is not None:
        if not args.side:
            parser.error("--round needs --side")
        stage = side_stage_of_round(parser, args.round_number)
    else:
        stage = None

    if args.side:
        connection = await asyncpg.connect(_database_url())
        try:
            if args.command == "show":
                await show_side(connection, args.tournament_id, stage)
            else:
                print(await resolve_side(connection, args.tournament_id, args.hotkey, args.command, stage))
        finally:
            await connection.close()
        return

    table = "tournament_participants"
    connection = await asyncpg.connect(_database_url())
    try:
        if args.command == "show":
            rows = await connection.fetch(
                f"""
                SELECT hotkey, code_review
                FROM {table}
                WHERE tournament_id = $1
                ORDER BY hotkey
                """,
                args.tournament_id,
            )
            if not rows:
                print("no round-2 code reviews")
                return
            for row in rows:
                print(f"{row['hotkey']}\t{row['code_review'] or 'not reviewed'}")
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
            WHERE tournament_id = $1 AND hotkey = $2
              AND (code_review = ANY($4::text[]) OR ($5 AND code_review IS NULL))
            """,
            args.tournament_id,
            args.hotkey,
            status,
            reviewable_statuses,
            # skip may also cover an entrant not reviewed yet (e.g. while the review API is down)
            args.command == "skip",
        )
        if result != "UPDATE 1":
            raise SystemExit(
                "No reviewable code review (pending/needs_review/error, or not reviewed yet for skip) "
                "matched that tournament and hotkey."
            )
        print(f"Code review marked {status}. The tournament resumes on the next validator cycle.")
    finally:
        await connection.close()


if __name__ == "__main__":
    asyncio.run(main())
