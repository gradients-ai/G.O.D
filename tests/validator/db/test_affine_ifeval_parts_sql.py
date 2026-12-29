"""task_nodes.affine_score / ifeval_prompt_strict: written with the losses, read into the tournament scores and the task
audit only where stored, so every other task's rows and JSON are unchanged (mocked DB)."""

import json
import uuid
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import validator.db.constants as cst
from validator.db.sql import submissions_and_scoring as scoring_sql
from validator.tasks.models import HotkeyDetails


TASK_ID = uuid.uuid4()
HOTKEY = "5Miner"


def _mock_psql(fetch=None):
    conn = MagicMock()
    conn.fetch = AsyncMock(return_value=fetch or [])
    conn.execute = AsyncMock(return_value="INSERT 0 1")
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    psql = MagicMock()
    psql.connection = AsyncMock(return_value=cm)
    return psql, conn


async def test_the_losses_write_sets_both_parts_and_clears_them_when_absent():
    psql, conn = _mock_psql()
    await scoring_sql.set_task_node_losses(TASK_ID, HOTKEY, 0.9, 0.9, psql, affine_score=0.6, ifeval_prompt_strict=0.6)

    query, *args = conn.execute.await_args.args
    assert f"{cst.AFFINE_SCORE} = $15" in query and f"{cst.IFEVAL_PROMPT_STRICT} = $16" in query
    assert args[14:] == [0.6, 0.6]

    await scoring_sql.set_task_node_losses(TASK_ID, HOTKEY, 1.5, 1.5, psql)
    _, *args = conn.execute.await_args.args
    assert args[14:] == [None, None]


def _score_row(**extra) -> dict:
    return {
        cst.HOTKEY: HOTKEY,
        cst.TASK_NODE_QUALITY_SCORE: 1.0,
        cst.TEST_LOSS: 0.9,
        cst.SYNTH_LOSS: 0.9,
        cst.SCORE_REASON: None,
        cst.ARTIFACT_BYTES: None,
        cst.DECODER_BYTES: None,
        cst.DECODER_SHA256: None,
        cst.PASSED_BAR: None,
        cst.FREEFORM_PENALTY: None,
        cst.QUANT_FAILURE: None,
        cst.EVAL_GPU: None,
        **extra,
    }


async def test_the_task_scores_carry_the_parts_only_where_stored():
    rows = [
        _score_row(**{cst.AFFINE_SCORE: 0.6, cst.IFEVAL_PROMPT_STRICT: 0.6}),
        _score_row(**{cst.AFFINE_SCORE: None, cst.IFEVAL_PROMPT_STRICT: None}),
    ]
    psql, conn = _mock_psql(fetch=rows)

    affine, other = await scoring_sql.get_all_scores_and_losses_for_task(TASK_ID, psql)

    assert f"{cst.AFFINE_SCORE}" in conn.fetch.await_args.args[0]
    assert (affine[cst.AFFINE_SCORE], affine[cst.IFEVAL_PROMPT_STRICT]) == (0.6, 0.6)
    # Every other task: the keys it had before, no more.
    assert other == {key: value for key, value in _score_row().items()}


def _details(**parts) -> HotkeyDetails:
    return HotkeyDetails(hotkey=HOTKEY, quality_score=1.0, test_loss=0.9, synth_loss=0.9, repo="org/repo", rank=1, **parts)


def test_the_audit_row_shows_the_parts_only_on_an_affine_task():
    plain = json.loads(_details().model_dump_json())
    assert cst.AFFINE_SCORE not in plain and cst.IFEVAL_PROMPT_STRICT not in plain
    assert set(plain) == {
        "hotkey", "submission_id", "quality_score", "test_loss", "synth_loss", "repo", "rank", "score_reason",
        "offer_response", "quant_scorecard",
    }  # fmt: skip

    affine = _details(affine_score=0.6, ifeval_prompt_strict=0.6).model_dump()
    assert (affine[cst.AFFINE_SCORE], affine[cst.IFEVAL_PROMPT_STRICT]) == (0.6, 0.6)
