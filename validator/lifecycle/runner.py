from dotenv import load_dotenv


load_dotenv(".vali.env", override=True)

import asyncio

from core.logging import get_logger
from validator.app.config import load_config
from validator.infrastructure.cache import cleanup_temp_files
from validator.lifecycle.tasks import process_completed_tasks
from validator.lifecycle.tasks import process_pending_tasks
from validator.nodes.refresh import refresh_nodes_periodically
from validator.tasks.details import try_db_connections
from validator.tasks.requests import missing_prep_dependency


logger = get_logger(__name__)


async def run_validator_cycles() -> None:
    config = load_config()
    await try_db_connections(config)
    if missing := missing_prep_dependency():
        logger.error(
            f"Quant data prep cannot run in this install ({missing}): install the validator extra "
            f"(pip install -e '.[validator]') and restart validator_cycle. Quant tasks are held in prep until then."
        )

    cleanup_temp_files()

    await asyncio.gather(
        process_pending_tasks(config),
        refresh_nodes_periodically(config),
        process_completed_tasks(config)
    )


if __name__ == "__main__":
    asyncio.run(run_validator_cycles())
