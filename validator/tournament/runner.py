import asyncio

from core.logging import get_logger
from validator.app.config import load_config
from validator.side_tournament.driver import process_side_tournaments
from validator.tasks.details import try_db_connections
from validator.tournament.tournament_manager import process_active_tournaments
from validator.tournament.tournament_manager import process_freeform_publications
from validator.tournament.tournament_manager import process_pending_rounds
from validator.tournament.tournament_manager import process_pending_tournaments
from validator.tournament.tournament_manager import process_tournament_scheduling
from validator.tournament.transfer_monitoring import transfer_monitoring_cycle


logger = get_logger(__name__)


async def cycle():
    config = load_config()

    await try_db_connections(config)

    await asyncio.gather(
        # this monitors TAO transfers and updates coldkey balances
        transfer_monitoring_cycle(config),
        process_pending_tournaments(config),
        # this processes pending rounds by creating tasks and assigning nodes
        process_pending_rounds(config),
        # this advances the tournament till completion
        process_active_tournaments(config),
        # this publishes (and retries) the freeform decoder releases and boss-round decoded models
        process_freeform_publications(config),
        # this auto-creates tournaments on schedule
        process_tournament_scheduling(config),
        # the affine answers side tournament; idles unless SIDE_TOURNAMENT_ENABLED=true (default off)
        process_side_tournaments(config),
    )


if __name__ == "__main__":
    asyncio.run(cycle())
