import os

from fastapi import Depends
from fastapi import HTTPException
from fastapi.routing import APIRouter
from fiber.miner.dependencies import blacklist_low_stake
from fiber.miner.dependencies import verify_get_request

from core.models.payload_models import StageAnswers
from core.models.payload_models import TrainingRepoResponse
from core.models.tournament_models import TournamentType


# The affine answers side tournament's stages, one answers file each (validator/side_tournament/stages.py).
ANSWER_STAGES = ("if", "maths", "code")


def entered_tournaments() -> set[str]:
    return {name.strip().lower() for name in os.getenv("MINER_TOURNAMENT_TYPES", "").split(",") if name.strip()}


# MINER-FACING: MINER_ANSWERS_SHA256_<STAGE> and MINER_ANSWERS_URL_<STAGE> (IF, MATHS, CODE) are new miner env vars.
def stage_answers_from_env() -> dict[str, StageAnswers] | None:
    """One answers file per stage from MINER_ANSWERS_SHA256_<STAGE> and MINER_ANSWERS_URL_<STAGE> (IF, MATHS, CODE); a
    stage with neither set is left out (played without answers). None when no stage is set."""
    out = {}
    for stage in ANSWER_STAGES:
        sha = os.getenv(f"MINER_ANSWERS_SHA256_{stage.upper()}") or ""
        url = os.getenv(f"MINER_ANSWERS_URL_{stage.upper()}") or ""
        if sha or url:
            out[stage] = StageAnswers(answers_sha256=sha, answers_url=url)
    return out or None


async def get_training_repo(task_type: TournamentType) -> TrainingRepoResponse:
    if task_type.value not in entered_tournaments():
        raise HTTPException(status_code=404, detail="not entering this tournament")
    return TrainingRepoResponse(
        github_repo="https://github.com/rayonlabs/G.O.D",
        commit_hash="5f161f642cd578b829e72dedd8444a491b9bbca3",
        github_token=None,  # Optional, only if the repository is private. Leave as None if not using a private repository.
        requested_datasets=None,
        # Affine answers side tournament only: sha256 of your answers JSON (see ops/tools/side_tournament/check_answers.py) and
        # the URL it can be downloaded from after the deadline. Leave both unset for other tournaments.
        answers_sha256=os.getenv("MINER_ANSWERS_SHA256") or None,
        answers_url=os.getenv("MINER_ANSWERS_URL") or None,
        # Those two are the "if" stage's file. Or one answers file per stage (if, maths, code): MINER_ANSWERS_SHA256_<STAGE>
        # and MINER_ANSWERS_URL_<STAGE>. When any is set, the two fields above are ignored; a stage you leave out is played
        # without answers.
        stage_answers=stage_answers_from_env(),
    )


def factory_router() -> APIRouter:
    router = APIRouter()

    router.add_api_route(
        "/training_repo/{task_type}",
        get_training_repo,
        tags=["Subnet"],
        methods=["GET"],
        response_model=TrainingRepoResponse,
        summary="Get Training Repo",
        description="Retrieve the training repository and commit hash for the tournament.",
        dependencies=[Depends(blacklist_low_stake), Depends(verify_get_request)],
    )

    return router
