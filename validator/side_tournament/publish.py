"""Publishing the Cascade tournament's winner repo, by the rule of the main tournaments
(tournament_manager.upload_completed_tournament_winner): once the tournament is completed, the winner's repo at its
entered commit is re-uploaded to the org (repo_uploader.upload_tournament_participant_repository, position 1) and stored as
its participant row's backup_repo. Idempotent (a winner with a backup_repo is skipped); a failed upload is retried at most
every WINNER_UPLOAD_RETRY_INTERVAL seconds. The winner is the final verdict's winner_hotkey; when the boss holds there is
no new winner and nothing is published.

The repo carries the winner's answers/ (up to repo_answers.MAX_ENTRY_ANSWERS_BYTES), over GitHub's 2 GB per-push limit,
so it is pushed in batches: the code first, then answers/ in commits of at most repo_uploader.MAX_BATCH_PUSH_BYTES.
"""

from datetime import datetime
from datetime import timezone

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tournaments as tournament_sql
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.side_tournament.repo_answers import ANSWERS_DIR
from validator.tournament import constants as t_cst
from validator.tournament import repo_uploader


logger = get_logger(__name__)

_attempted_at: dict[str, datetime] = {}


async def publish_completed_winner(config: Config, now: datetime | None = None) -> str | None:
    """Publish the winner repo of the latest completed Cascade tournament; its url, or None when there is nothing to do
    (or the upload failed). Never raises."""
    db = config.psql_db
    now = now or datetime.now(timezone.utc)
    try:
        tournament = await tournament_sql.get_latest_completed_tournament(db, TournamentType.CASCADE)
        if tournament is None:
            return None
        tid = tournament.tournament_id
        verdict = await side_sql.get_side_final_verdict(tid, db)
        hotkey = (verdict or {}).get("winner_hotkey")
        if not hotkey:
            return None  # no verdict yet, or the boss holds: no new winner
        winner = await tournament_sql.get_tournament_participant(tid, hotkey, db)
        if winner is None or winner.backup_repo or not winner.training_repo:
            return None
        last = _attempted_at.get(tid)
        if last and (now - last).total_seconds() < t_cst.WINNER_UPLOAD_RETRY_INTERVAL:
            return None
        _attempted_at[tid] = now
        logger.info(f"Cascade tournament {tid} is completed; publishing the winner repo of {hotkey}")
        url = await repo_uploader.upload_tournament_participant_repository(
            tournament_id=tid,
            tournament_type=TournamentType.CASCADE.value,
            participant_hotkey=hotkey,
            training_repo=winner.training_repo,
            commit_hash=winner.training_commit_hash or "",
            config=config,
            position=1,
            participant_github_token=winner.github_token,
            batched_dirs=(ANSWERS_DIR,),
        )
        if url:
            await tournament_sql.update_tournament_participant_backup_repo(tid, hotkey, url, db)
            logger.info(f"Published the cascade winner repo of {hotkey}: {url}")
        return url
    except Exception as e:  # noqa: BLE001 - retried on a later cycle
        logger.error(f"Publishing the cascade winner repo failed: {type(e).__name__}: {e}", exc_info=True)
        return None
