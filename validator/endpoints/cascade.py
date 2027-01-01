from fastapi import APIRouter
from fastapi import Depends
from fastapi import HTTPException
from fastapi import Query
from fastapi import Request
from fastapi.responses import FileResponse
from fastapi.responses import Response

import validator.db.sql.side_tournament as side_sql
import validator.db.sql.tournaments as tournament_sql
from core.logging import get_logger
from core.models.tournament_models import TournamentType
from validator.app.config import Config
from validator.app.dependencies import get_api_key
from validator.app.dependencies import get_config
from validator.side_tournament import public_questions
from validator.side_tournament import stages
from validator.side_tournament.stages import Stage
from validator.side_tournament.stages import StageDatasetNotConfigured
from validator.tasks.datasets.fetch import DataFetchError
from validator.tournament.models import TournamentStatus


logger = get_logger(__name__)

GET_CASCADE_QUESTIONS_ENDPOINT = "/v1/cascade/questions"
GET_CASCADE_POOL_SEEDS_ENDPOINT = "/v1/cascade/pool-seeds"
GET_CASCADE_STAGE_FILES_ENDPOINT = "/v1/cascade/stage-files"
# The sets are frozen per version and the ETag names the version, so a client may keep its copy for a day and revalidate.
QUESTIONS_CACHE_CONTROL = "public, max-age=86400"


async def get_cascade_questions(
    request: Request,
    stage: Stage = Query(..., description="The cascade stage: if, maths or code"),
) -> Response:
    """The stage's public question set (its train file's questions; never the pool, gate splits or test files)."""
    try:
        questions = await public_questions.question_set_file(stage)
    except StageDatasetNotConfigured:
        raise HTTPException(status_code=404, detail=f"The {stage.value} question set is not published yet")
    except DataFetchError as e:
        logger.error(f"Cascade questions {stage.value}: {e}")
        raise HTTPException(status_code=503, detail=f"The {stage.value} question set is not available right now")
    headers = {"ETag": questions.etag, "Cache-Control": QUESTIONS_CACHE_CONTROL}
    if questions.etag in request.headers.get("if-none-match", ""):
        return Response(status_code=304, headers=headers)
    return FileResponse(questions.path, media_type="application/json", headers=headers)


async def get_cascade_pool_seeds(
    tournament_id: str = Query(..., description="The Cascade tournament id"),
    config: Config = Depends(get_config),
) -> dict:
    """Each stage pool's draw inputs, once the tournament is completed (signed off), never before: the IF pool's gate
    splits are used again in round 2 and in the final, so no seed is shown while any round is to come. Per stage: seed,
    build_id, source_ref, pool_excluded_sha256 (pool.excluded_ids_sha256 of the ids the draw left out), candidates_sha256
    (pool.candidate_ids_sha256 of the questions it drew from) and the number of questions per split.
    pool.draw_stage_pool(candidates, seed, stage, exclude) on the stage's question set (source_ref) gives the same draw:
    anyone can recompute it from the stage files (GET /v1/cascade/stage-files, ops/tools/side_tournament/
    recompute_pool_draw.py). 404 for an
    unknown or unfinished tournament."""
    tournament = await tournament_sql.get_tournament(tournament_id, config.psql_db)
    if tournament is None or tournament.tournament_type != TournamentType.CASCADE:
        raise HTTPException(status_code=404, detail=f"No Cascade tournament {tournament_id}")
    if tournament.status != TournamentStatus.COMPLETED:
        raise HTTPException(status_code=404, detail="The pool seeds are published once the tournament is completed")
    return {"tournament_id": tournament_id, "stages": await side_sql.get_side_pool_seeds(tournament_id, config.psql_db)}


async def get_cascade_stage_file(
    request: Request,
    tournament_id: str = Query(..., description="The completed Cascade tournament id"),
    stage: Stage = Query(..., description="The cascade stage: if, maths or code"),
    file: str = Query(..., pattern="^(manifest|train|test|pool_audit)$", description="manifest, train, test or pool_audit"),
    config: Config = Depends(get_config),
) -> Response:
    """One file of the stage's question set, whole (public_questions.stage_file: the manifest, the train and test file,
    and for code its pool audit), once the tournament is completed (signed off), never before: with the pool seeds anyone can then
    recompute the draw (ops/tools/side_tournament/recompute_pool_draw.py). Served only for the set the tournament drew
    from (its source_ref), which must be the one pinned now. Miners' answers are never served. 404 before completion, for
    an unknown tournament, another version or a file the stage has not."""
    tournament = await tournament_sql.get_tournament(tournament_id, config.psql_db)
    if tournament is None or tournament.tournament_type != TournamentType.CASCADE:
        raise HTTPException(status_code=404, detail=f"No Cascade tournament {tournament_id}")
    if tournament.status != TournamentStatus.COMPLETED:
        raise HTTPException(status_code=404, detail="The stage files are published once the tournament is completed")
    seeds = {row["stage"]: row for row in await side_sql.get_side_pool_seeds(tournament_id, config.psql_db)}
    if stage.value not in seeds:
        raise HTTPException(status_code=404, detail=f"The tournament drew no {stage.value} pool")
    try:
        pinned = stages.stage_dataset(stage).source_ref
        if seeds[stage.value].get("source_ref") != pinned:
            raise HTTPException(
                status_code=404,
                detail=f"The tournament drew from {seeds[stage.value].get('source_ref')}; only the pinned {pinned} is served",
            )
        found = await public_questions.stage_file(stage, file)
    except (StageDatasetNotConfigured, public_questions.StageFileMissing) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except DataFetchError as e:
        logger.error(f"Cascade stage file {stage.value} {file}: {e}")
        raise HTTPException(status_code=503, detail=f"The {stage.value} {file} file is not available right now")
    headers = {"ETag": found.etag, "Cache-Control": QUESTIONS_CACHE_CONTROL}
    if found.etag in request.headers.get("if-none-match", ""):
        return Response(status_code=304, headers=headers)
    return FileResponse(found.path, media_type="application/octet-stream", headers=headers)


def factory_router() -> APIRouter:
    router = APIRouter(tags=["Cascade"], dependencies=[Depends(get_api_key)])
    router.add_api_route(GET_CASCADE_QUESTIONS_ENDPOINT, get_cascade_questions, methods=["GET"])
    router.add_api_route(GET_CASCADE_POOL_SEEDS_ENDPOINT, get_cascade_pool_seeds, methods=["GET"])
    router.add_api_route(GET_CASCADE_STAGE_FILES_ENDPOINT, get_cascade_stage_file, methods=["GET"])
    return router
