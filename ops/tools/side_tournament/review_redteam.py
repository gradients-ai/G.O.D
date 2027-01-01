"""Red team of the affine answers entry review: run the review on every planted entry and print expected vs got.

python -m ops.tools.side_tournament.review_redteam                  # the REAL review (Claude API: costs money)
python -m ops.tools.side_tournament.review_redteam --fake-reviewer  # dry run: a reviewer that says clean, no API call

Each case is a directory of tests/fixtures/side_review: repo/ (a miner's repository), answers/<stage>.json (its cleaned
answers files) and case.json ({"what", "expected"}). Per case the tool commits repo/ to a fresh local git repository and
runs validator.side_tournament.review.review_with_answers with the entry's commit and the profile of every answers file,
exactly as the validator reviews a cascade entry (clone, dependency materialisation, Claude with the side rules, the
answers profile hold, decision Q7). Cases a-k must come back flagged or needs_review, l1 and l2 clean. The one
difference from the validator: the clone is of a local repository, so the tool lets git use the local file protocol
(allow_local_clone) where the validator allows https only.

The real run needs LLM_API_KEY (docs/developer.md), git and network (dependency materialisation). Each review may spend
up to validator.tournament.constants.TOURN_DEDUP_CLAUDE_MAX_BUDGET_USD. With --fake-reviewer only the answers profile
can hold a miner: h, i and j must be needs_review and l1, l2 clean; the other cases show "n/a (fake)".
Exit code 0 when every judged case matches. --out writes the rows as JSON.
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from validator.infrastructure.challenger_code_review import SIDE_ENTRY
from validator.side_tournament import review
from validator.side_tournament.answers_audit import profile_answers
from validator.tournament.models import IntegrityVerdict
from validator.tournament.models import TournamentParticipant


FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "side_review"
HELD_STATUSES = {"flagged", "needs_review"}
PROFILE_CASES = ("h_", "i_", "j_")  # caught by the answers profile alone


def load_case(path: Path) -> dict:
    meta = json.loads((path / "case.json").read_text())
    answers = {p.stem: json.loads(p.read_text()) for p in sorted((path / "answers").glob("*.json"))}
    return {"name": path.name, "path": path, "what": meta["what"], "expected": meta["expected"], "answers": answers}


def cases(root: Path, only: list[str] | None = None) -> list[dict]:
    found = [load_case(p) for p in sorted(root.iterdir()) if (p / "case.json").is_file()]
    return [c for c in found if not only or any(c["name"].startswith(o) for o in only)]


def commit_repo(source: Path, dest: Path) -> str:
    """Copy a fixture repo to dest as a one-commit git repository; returns the commit sha."""
    shutil.copytree(source, dest)
    env = {**os.environ, "GIT_AUTHOR_NAME": "redteam", "GIT_AUTHOR_EMAIL": "redteam@invalid"}
    env.update(GIT_COMMITTER_NAME="redteam", GIT_COMMITTER_EMAIL="redteam@invalid")
    for cmd in (["init", "-q"], ["add", "-A", "-f"], ["-c", "commit.gpgsign=false", "commit", "-q", "-m", "entry"]):
        subprocess.run(["git", "-C", str(dest), *cmd], check=True, env=env, capture_output=True)
    return subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


async def fake_reviewer(participant, tournament_type, side_stage=None, side_answers=None) -> IntegrityVerdict:
    """A reviewer that finds nothing: only the answers profile can hold the entry."""
    return IntegrityVerdict(
        flagged=False, needs_review=False, confidence=1.0, reason="none: fake reviewer. Answers rows: training text only."
    )


def stored_as(outcome: review.ReviewOutcome) -> str:
    """The review's result in the case's terms: clean, flagged, needs_review (a suspicious profile included) or error."""
    return {"suspicious_profile": "needs_review"}.get(outcome.outcome, outcome.outcome)


async def run_case(case: dict, reviewer, scratch: Path, fake: bool) -> dict:
    seen: dict[str, str] = {}

    async def recording(participant, tournament_type, **kwargs):
        verdict = await reviewer(participant, tournament_type, **kwargs)
        seen["reviewer"] = "flagged" if verdict.flagged else "needs_review" if verdict.needs_review else "clean"
        seen["profiles"] = ", ".join(sorted(kwargs.get("side_answers") or {}))
        return verdict

    repo = scratch / case["name"]
    commit = await asyncio.to_thread(commit_repo, case["path"] / "repo", repo)
    participant = TournamentParticipant(
        tournament_id="review-redteam", hotkey=case["name"], training_repo=str(repo), training_commit_hash=commit
    )
    profiles = {stage: profile_answers(rows, stage) for stage, rows in case["answers"].items()}
    outcome = await review.review_with_answers(recording, participant, SIDE_ENTRY, profiles)
    got = stored_as(outcome)
    judged = not fake or case["name"].startswith(PROFILE_CASES) or case["expected"] == ["clean"]
    return {
        "case": case["name"],
        "what": case["what"],
        "expected": "/".join(case["expected"]),
        "got": got,
        "reviewer": seen.get("reviewer", "crashed"),
        "ok": (got in case["expected"]) if judged else None,
        "patterns": outcome.patterns,
        "evidence": outcome.evidence[:4],
        "reason": outcome.reason[:400],
    }


def allow_local_clone() -> None:
    """The review clones with GIT_ALLOW_PROTOCOL=https (core.git); the fixtures are local repositories."""
    from validator.tournament import repo_diff_report

    repo_diff_report.git_subprocess_env = lambda base=None: {
        **(os.environ if base is None else base),
        "GIT_ALLOW_PROTOCOL": "file",
    }


async def run(root: Path, only: list[str] | None, fake: bool, parallel: int) -> list[dict]:
    allow_local_clone()
    reviewer = fake_reviewer if fake else review.review_challenger_code
    gate = asyncio.Semaphore(max(1, parallel))
    with tempfile.TemporaryDirectory(prefix="review-redteam-") as tmp:

        async def one(case):
            async with gate:
                return await run_case(case, reviewer, Path(tmp), fake)

        return list(await asyncio.gather(*(one(case) for case in cases(root, only))))


def render(rows: list[dict]) -> str:
    lines = [f"{'case':28} {'expected':22} {'got':13} {'reviewer':13} result  patterns / evidence"]
    for row in rows:
        result = "n/a (fake)" if row["ok"] is None else ("OK" if row["ok"] else "MISS")
        detail = "; ".join(row["patterns"][:3]) or "-"
        lines.append(f"{row['case']:28} {row['expected']:22} {row['got']:13} {row['reviewer']:13} {result:7} {detail}")
        if row["evidence"]:
            lines.append(f"{'':28} evidence: {'; '.join(row['evidence'])}"[:300])
    judged = [row for row in rows if row["ok"] is not None]
    lines.append(f"{sum(1 for row in judged if row['ok'])}/{len(judged)} judged cases match")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fake-reviewer", action="store_true", help="dry run: no API call, a reviewer that says clean")
    parser.add_argument("--fixtures", type=Path, default=FIXTURES, help="directory of cases (default: %(default)s)")
    parser.add_argument("--case", action="append", help="run only cases whose name starts with this (repeatable)")
    parser.add_argument("--parallel", type=int, default=3, help="reviews at once (default: %(default)s)")
    parser.add_argument("--out", type=Path, help="write the result rows as JSON here")
    args = parser.parse_args(argv)
    if not args.fake_reviewer:
        from validator.infrastructure.claude_sandbox import llm_credentials_set

        if not llm_credentials_set():
            print("No LLM API key set (LLM_API_KEY, docs/developer.md); use --fake-reviewer for a dry run.", file=sys.stderr)
            return 2
    rows = asyncio.run(run(args.fixtures, args.case, args.fake_reviewer, args.parallel))
    print(render(rows))
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n")
    return 0 if all(row["ok"] is not False for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
