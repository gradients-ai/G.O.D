"""The Affine compression task: which slot of a quant tournament it takes and which model it compresses.

One created boss-round slot of each quant tournament (affine_slot, seeded by the tournament
id, never BOSS_R2_FREEFORM) is an Affine task instead of a compression of a text boss model: a self-contained quant task on
Affine's model, with the Affine rollouts as train data, graded by generation on held-out Affine maths prompts. Its kind,
format and budget are still the slot's (quant_kind_draw.quant_slot_draw).

The model is Affine's published Affine-I-9B (AFFINE_QUANT_SOURCE_REPO at AFFINE_QUANT_SOURCE_REVISION), as a text-only bf16
copy in the team's hub org (AFFINE_QUANT_MODEL_REPO), pinned to AFFINE_QUANT_MODEL_REVISION: affine_quant_model refuses the
copy when its current commit is another one, so nothing pushed over the checked weights is ever handed to miners.
"""

import asyncio
import random
from huggingface_hub import HfApi

from core.constants.credentials import HUGGINGFACE_TOKEN
from core.logging import get_logger
from validator.app.config import Config
from validator.tasks.datasets import constants as data_cst
from validator.tasks.quant_input_repo import full_model_rejection
from validator.tournament import constants as t_cst
from validator.tournament import quant_kind_draw
from validator.tournament.models import QUANT_SLOT_BY_SEED_ROLE
from validator.tournament.models import QuantSourceSlot
from validator.tournament.models import SeedRole


logger = get_logger(__name__)


def affine_slot(tournament_id: str) -> QuantSourceSlot:
    """The slot of a quant tournament that is its Affine task. Seeded by the tournament id, so every validator, restart and
    replacement agrees."""
    return random.Random(f"{tournament_id}:affine_slot").choice(t_cst.AFFINE_QUANT_SLOT_CHOICES)


async def tournament_affine_slot(tournament_id: str, config: Config) -> QuantSourceSlot | None:
    """affine_slot for a stored tournament."""
    return affine_slot(tournament_id)


async def is_affine_role(role: SeedRole, tournament_id: str, config: Config) -> bool:
    """Whether a quant seed role's slot is the tournament's Affine task."""
    slot = QUANT_SLOT_BY_SEED_ROLE.get(role)
    return slot is not None and slot == await tournament_affine_slot(tournament_id, config)


# --- the model -----------------------------------------------------------------------------------------------------


async def affine_quant_model() -> str:
    """The repo a new Affine task compresses: AFFINE_QUANT_MODEL_REPO, checked to be a full model at
    AFFINE_QUANT_MODEL_REVISION. ValueError otherwise (the task is not created and the caller retries later)."""
    repo, revision = t_cst.AFFINE_QUANT_MODEL_REPO, t_cst.AFFINE_QUANT_MODEL_REVISION
    rejection = await full_model_rejection(repo)
    if rejection is not None:
        raise ValueError(f"Affine model {repo} is not usable: {rejection}")
    info = await asyncio.to_thread(
        HfApi(token=HUGGINGFACE_TOKEN).model_info, repo, timeout=data_cst.HF_MODEL_INFO_TIMEOUT_SECONDS
    )
    if info.sha != revision:
        raise ValueError(f"Affine model {repo} is at commit {info.sha}, not the checked {revision}")
    logger.info(f"AFFINE_QUANT: Affine model {repo}@{revision} (text-only copy of {t_cst.AFFINE_QUANT_SOURCE_REPO})")
    return repo
