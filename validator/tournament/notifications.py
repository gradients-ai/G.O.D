import httpx

from core.logging import get_logger


logger = get_logger(__name__)


async def notify_model_prep_failure_limit(task_id: str, prep_identity: str, discord_url: str | None):
    """Best-effort alert when a task reaches its third failed prep attempt."""
    if not discord_url:
        return
    try:
        message = (
            "Model prep failed three times.\n"
            f"Task ID: {task_id}\n"
            f"Prep identity: {prep_identity}\n"
            "The existing model-prep retry behavior has not been changed."
        )
        await send_to_discord(discord_url, message)
    except Exception as e:
        logger.error(f"Failed to send Discord notification for model prep failures: {e}")


async def notify_quant_decode_infra_error(task_id: str, hotkey: str, detail: str, discord_url: str | None):
    """Best-effort alert that a freeform decode needs a human: our fault, so it is held, never scored."""
    if not discord_url:
        return
    try:
        message = (
            "Quant freeform decode needs attention (infra, not scored).\n"
            f"Task ID: {task_id}\n"
            f"Hotkey: {hotkey}\n"
            f"Detail: {detail}\n"
            "Training stays SUCCESS; the task is held before PREEVALUATION. Re-run the decode on the trainer with "
            f"`python -m trainer.quant_decode.rerun {task_id} {hotkey}` and the orchestrator picks the result up "
            "on its next cycle."
        )
        await send_to_discord(discord_url, message)
    except Exception as e:
        logger.error(f"Failed to send Discord notification for quant decode infra error: {e}")


async def notify_freeform_release_problem(subject: str, detail: str, discord_url: str | None):
    """Best-effort alert that a freeform publication (decoder release, decoded model) was refused or failed."""
    if not discord_url:
        return
    try:
        await send_to_discord(discord_url, f"Freeform publication problem: {subject}\n{detail}")
    except Exception as e:
        logger.error(f"Failed to send Discord notification for freeform release problem: {e}")


DISCORD_MESSAGE_LIMIT = 2000
_TRUNCATED = "\n... (truncated)"


def _fit_discord(message: str) -> str:
    """Discord refuses a message over 2000 characters, so a longer one is cut rather than lost."""
    if len(message) <= DISCORD_MESSAGE_LIMIT:
        return message
    return message[: DISCORD_MESSAGE_LIMIT - len(_TRUNCATED)] + _TRUNCATED


async def send_to_discord(webhook: str, message: str):
    async with httpx.AsyncClient() as client:
        payload = {"content": _fit_discord(message)}
        response = await client.post(webhook, json=payload)
        if response.status_code >= 300:
            logger.error(f"Discord webhook refused a message ({response.status_code}): {response.text[:300]}")
        return response

async def notify_tournament_started(tournament_id: str, tournament_type: str, participants: int, discord_url: str | None):
    if not discord_url:
        logger.debug(f"No Discord webhook configured; not announcing the start of tournament {tournament_id}")
        return
    try:
        message = (
            f"Tournament Started!\nTournament ID: {tournament_id}\nType: {tournament_type}\n"
            f"Participants: {participants}\nStatus: ACTIVE"
        )
        await send_to_discord(discord_url, message)
    except Exception as e:
        logger.error(f"Failed to send Discord notification for tournament start: {e}")

async def notify_tournament_completed(
    tournament_id: str, tournament_type: str, winner: str, discord_url: str | None, diff_report: str | None = None
):
    if not discord_url:
        logger.debug(f"No Discord webhook configured; not announcing the completion of tournament {tournament_id}")
        return
    try:
        message = (
            f"Tournament Completed!\nTournament ID: {tournament_id}\nType: {tournament_type}\nWinner: {winner}\nStatus: COMPLETED"
        )
        if diff_report:
            message += f"\nDiff Report: {diff_report}"
        await send_to_discord(discord_url, message)
    except Exception as e:
        logger.error(f"Failed to send Discord notification for tournament completion: {e}")


async def notify_tournament_dedup_autoremoved(
    tournament_id: str, tournament_type: str, clusters, flagged: list[str], discord_url: str
):
    """R1 info ping: deterministic hash duplicates auto-removed before training."""
    try:
        lines = [
            "Dedup (R1, pre-training): auto-removed exact/normalized duplicate submissions.",
            f"Tournament: {tournament_id} ({tournament_type})",
            f"Removed {len(flagged)} duplicate(s) across {len(clusters)} cluster(s); boss protected.",
        ]
        for index, cluster in enumerate(clusters, 1):
            lines.append(f"  Cluster {index} [{cluster.basis}]: {', '.join(cluster.members)}")
        await send_to_discord(discord_url, "\n".join(lines))
    except Exception as e:
        logger.error(f"Failed to send Discord notification for R1 dedup: {e}")


# Keeps the R2 dedup alert under Discord's limit even when every pair failed.
JUDGE_ERROR_ALERT_CHARS = 400
NO_VERDICT_PAIRS_SHOWN = 12
MAX_CLUSTERS_SHOWN = 4
CLUSTER_REASON_ALERT_CHARS = 150


async def notify_tournament_dedup_review(
    tournament_id: str,
    tournament_type: str,
    round_id: str,
    clusters,
    flagged: list[str],
    report_url: str | None,
    discord_url: str,
    unresolved_pairs: list[tuple[str, str]] | None = None,
    pairs_judged: int = 0,
    judge_errors: list[str] | None = None,
):
    """R2 ping: duplicates flagged, or pairs the judge could not decide; tournament halted pending approval.

    When the judge failed on pairs, the message leads with that error: "0 flagged" then means "not checked", not
    "no duplicates"."""
    try:
        unresolved = unresolved_pairs or []
        if unresolved and flagged:
            headline = (
                f"Dedup (R2): functional duplicates flagged, and the Claude judge failed on {len(unresolved)} of "
                f"{max(pairs_judged, len(unresolved))} pairs; tournament halted pending manual review."
            )
        elif unresolved and len(unresolved) >= pairs_judged:
            headline = (
                f"Dedup (R2): ERROR, the Claude judge failed on all {len(unresolved)} pairs; nothing was checked. "
                "Tournament halted pending manual review."
            )
        elif unresolved:
            headline = (
                f"Dedup (R2): the Claude judge failed on {len(unresolved)} of {pairs_judged} pairs; "
                "tournament halted pending manual review."
            )
        else:
            headline = "Dedup (R2): functional duplicates flagged; tournament halted pending manual review."
        lines = [
            headline,
            f"Tournament: {tournament_id} ({tournament_type})",
            f"Guarded round: {round_id}",
        ]
        if unresolved:
            errors = judge_errors or []
            if errors:
                more = f" (+{len(errors) - 1} other error(s) in the logs)" if len(errors) > 1 else ""
                lines.append(f"Judge error: {errors[0][:JUDGE_ERROR_ALERT_CHARS]}{more}")
            shown = ", ".join(f"{a[:8]} vs {b[:8]}" for a, b in unresolved[:NO_VERDICT_PAIRS_SHOWN])
            rest = len(unresolved) - NO_VERDICT_PAIRS_SHOWN
            lines.append(f"No verdict ({len(unresolved)}): {shown}" + (f", +{rest} more" if rest > 0 else ""))
        lines.append(f"Flagged for removal ({len(flagged)}): {', '.join(flagged)}")
        for index, cluster in enumerate(clusters[:MAX_CLUSTERS_SHOWN], 1):
            reason = cluster.reason[:CLUSTER_REASON_ALERT_CHARS]
            lines.append(f"  Cluster {index} [{cluster.basis}]: {', '.join(cluster.members)} - {reason}")
        if len(clusters) > MAX_CLUSTERS_SHOWN:
            lines.append(f"  +{len(clusters) - MAX_CLUSTERS_SHOWN} more cluster(s) in the report")
        footer: list[str] = []
        if report_url:
            footer.append(f"Full report: {report_url}")
        footer.append("")
        footer.append("Review the report and code, then in the DB:")
        footer.append(
            "  approve: UPDATE tournament_dedup_reviews "
            f"SET status='approved', reviewed_at=now() WHERE round_id='{round_id}';"
        )
        footer.append("  edit first if needed: SET approved_eliminations='[\"hk\", ...]'::jsonb")
        footer.append(
            "  skip: UPDATE tournament_dedup_reviews "
            f"SET status='skipped', reviewed_at=now() WHERE round_id='{round_id}';"
        )
        tail = "\n".join(footer)
        if report_url and len(tail) > DISCORD_MESSAGE_LIMIT * 7 // 10:
            # A very long report URL would crowd out the approve/skip lines; point at the DB row instead.
            tail = "\n".join(["Full report: URL too long, see tournament_dedup_reviews.report_url", *footer[1:]])
        body = "\n".join(lines)
        room = DISCORD_MESSAGE_LIMIT - len(tail) - 1
        if len(body) > room:
            body = body[: room - len(_TRUNCATED)] + _TRUNCATED
        await send_to_discord(discord_url, body + "\n" + tail)
    except Exception as e:
        logger.error(f"Failed to send Discord notification for R2 dedup review: {e}")


async def notify_tournament_dedup_error(
    tournament_id: str, tournament_type: str, round_id: str, error: str, discord_url: str
):
    """R2 ping: the dedup gate failed to evaluate; tournament halted."""
    try:
        lines = [
            "Dedup (R2): gate failed to evaluate; tournament halted with no eliminations applied.",
            f"Tournament: {tournament_id} ({tournament_type})",
            f"Guarded round: {round_id}",
            f"Error: {error}",
            "",
            "Held without re-running until you act.",
            "Fix the cause and restart the validator, or insert a skip row to advance without eliminations:",
            (
                f"  INSERT INTO tournament_dedup_reviews (round_id, tournament_id, tournament_type, status) "
                f"VALUES ('{round_id}', '{tournament_id}', '{tournament_type}', 'skipped');"
            ),
        ]
        await send_to_discord(discord_url, "\n".join(lines))
    except Exception as e:
        logger.error(f"Failed to send Discord notification for R2 dedup gate error: {e}")


async def notify_tournament_dedup_resolved(
    tournament_id: str, tournament_type: str, eliminated: list[str], published, discord_url: str
):
    """R2 ping: review approved; duplicates eliminated and published."""
    try:
        lines = [
            "Dedup (R2): review approved; duplicates knocked out and tournament resuming.",
            f"Tournament: {tournament_id} ({tournament_type})",
            f"Eliminated ({len(eliminated)}): {', '.join(eliminated) if eliminated else 'none'}",
        ]
        for published_repo in published:
            lines.append(f"  Published: {published_repo.public_repo_url}")
        await send_to_discord(discord_url, "\n".join(lines))
    except Exception as e:
        logger.error(f"Failed to send Discord notification for R2 dedup resolution: {e}")


async def notify_challenger_code_review_paused(
    tournament_id: str,
    tournament_type: str,
    unreviewed: list[str],
    error: str,
    retry_delay_s: int,
    discord_url: str,
):
    """Round-2 code review is waiting out a transient API outage; nothing is recorded for the entrants."""
    try:
        command = "python -m ops.tools.tournament.code_review"
        lines = [
            "Round-2 code review paused: the review API keeps failing (temporary error). Round 2 waits.",
            f"Tournament: {tournament_id} ({tournament_type})",
            f"Not yet reviewed: {', '.join(unreviewed) or 'none'}",
            f"Error: {error}",
            "",
            f"The review retries by itself every {retry_delay_s // 60} min; this message repeats hourly while it fails.",
            f"To let an entrant play without a review: {command} skip {tournament_id} <hotkey>",
            "(A skip given while that entrant's review is running is replaced by the review's result.)",
        ]
        await send_to_discord(discord_url, "\n".join(lines))
    except Exception as e:
        logger.error(f"Failed to send Discord code review pause notice: {e}")


async def notify_challenger_code_review(
    tournament_id: str,
    tournament_type: str,
    hotkey: str,
    reason: str,
    report_url: str | None,
    discord_url: str,
):
    """Round-2 integrity finding awaiting an operator decision."""
    try:
        command = "python -m ops.tools.tournament.code_review"
        lines = [
            "Round-2 integrity check flagged a candidate; advancement to round 2 is paused.",
            f"Tournament: {tournament_id} ({tournament_type})",
            f"Candidate: {hotkey}",
            f"Reason: {reason}",
        ]
        if report_url:
            lines.append(f"Full report: {report_url}")
        lines.extend(
            [
                "",
                "Review the repository, then run one command:",
                f"  agree (eliminate before round 2): {command} agree {tournament_id} {hotkey}",
                f"  skip (let them play):             {command} skip {tournament_id} {hotkey}",
            ]
        )
        await send_to_discord(discord_url, "\n".join(lines))
    except Exception as e:
        logger.error(f"Failed to send Discord challenger code review: {e}")


