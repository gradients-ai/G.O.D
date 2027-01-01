from fastapi import APIRouter
from fastapi import Depends
from fastapi import HTTPException
from fastapi import Query
from fastapi import Request
from fastapi.responses import FileResponse
from fastapi.responses import Response

from core.logging import get_logger
from validator.app.dependencies import get_api_key
from validator.side_tournament import public_questions
from validator.side_tournament.stages import Stage
from validator.side_tournament.stages import StageDatasetNotConfigured
from validator.tasks.datasets.fetch import DataFetchError


logger = get_logger(__name__)

GET_CASCADE_QUESTIONS_ENDPOINT = "/v1/cascade/questions"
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


def factory_router() -> APIRouter:
    router = APIRouter(tags=["Cascade"], dependencies=[Depends(get_api_key)])
    router.add_api_route(GET_CASCADE_QUESTIONS_ENDPOINT, get_cascade_questions, methods=["GET"])
    return router
