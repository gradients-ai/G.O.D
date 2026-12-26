"""An Affine compression task: its creation from the content service's Affine build, and its prep (fresh build urls with
hash checks, a test set drawn like the Affine GRPO task's, calibration prompts from the rest of the pool)."""

import json
import os
import shutil
import uuid
from datetime import datetime
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import httpx
import pytest
from datasets import Dataset
from tenacity import stop_after_attempt
from tenacity import wait_none

import validator.tasks.datasets.constants as data_cst
import validator.tasks.synthetics.constants as synth_cst
from core.models.dataset_models import GrpoDatasetType
from core.models.dataset_models import InstructTextDatasetType
from core.models.quant_models import QuantFormat
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from tests.validator.tasks.test_create_affine_grpo_task import DS
from tests.validator.tasks.test_create_affine_grpo_task import NINE_B
from tests.validator.tasks.test_create_affine_grpo_task import TEST_URL
from tests.validator.tasks.test_create_affine_grpo_task import TRAIN_URL
from tests.validator.tasks.test_create_affine_grpo_task import _assign_task_id
from tests.validator.tasks.test_create_affine_grpo_task import _response
from tests.validator.tasks.test_quant_task_prep import FakeTokenizer
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.quant_loss import load_examples
from validator.lifecycle import constants as lifecycle_cst
from validator.lifecycle import tasks as lifecycle_tasks
from validator.tasks import requests
from validator.tasks.datasets import preparation
from validator.tasks.datasets.affine_grpo_data import AffineGrpoTaskData
from validator.tasks.datasets.calibration import CalibrationUnavailableError
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import GrpoRawTask
from validator.tasks.models import QuantFixedRawTask
from validator.tasks.models import QuantFreeformRawTask
from validator.tasks.models import is_affine_quant_task
from validator.tasks.synthetics import scheduler
from validator.tournament import affine_tasks
from validator.tournament.gpu_requirements import get_task_gpu_requirement


KING = "gradients-io-tournaments/affine-king-r000303-2d2554d2"
SPEC_FORMAT = QuantFormat.W4A16_SYM_G128
AFFINE_FETCH_FAILURES = lifecycle_cst.AFFINE_QUANT_PREP_FETCH_MAX_FAILURES


def _pool(n: int, duplicate_of: dict[int, int] | None = None) -> list[dict]:
    rows = [{"prompt": f"What is {i} + {i}?", "extra": {"answer": str(2 * i), "source": "affine"}} for i in range(n)]
    for index, original in (duplicate_of or {}).items():
        rows[index] = {**rows[index], "prompt": rows[original]["prompt"]}
    return rows


def _task(task_type=TaskType.QUANTFIXEDTASK, **overrides):
    fields = dict(
        task_id=uuid.uuid4(),
        is_organic=False,
        status=TaskStatus.PREPARING_DATA,
        model_id=KING,
        ds=DS,
        account_id=uuid.uuid4(),
        hours_to_complete=3.0,
        created_at=datetime(2027, 1, 4),
        dataset_type=scheduler.affine_quant_dataset_type(),
        training_data=TRAIN_URL,
        test_data=TEST_URL,
        file_format="s3",
        model_params_count=NINE_B,
    )
    fields.update(overrides)
    if task_type == TaskType.QUANTFIXEDTASK:
        return QuantFixedRawTask(**fields, quant_spec=SPEC_FORMAT.spec())
    return QuantFreeformRawTask(**fields)


# ----------------------------------------------------------------------------------------------------- creation


def _patch_creation(monkeypatch, response=None, pinned_build_id=None):
    """Unpinned unless a test pins a build: _response answers build 17, which a pinned build 8 would refuse."""
    monkeypatch.setattr(synth_cst, "AFFINE_GRPO_PINNED_BUILD_ID", pinned_build_id)
    seams = SimpleNamespace(
        ccs=AsyncMock(return_value=response or _response()),
        add_task=AsyncMock(side_effect=_assign_task_id),
        record=AsyncMock(),
        delete=AsyncMock(),
        params=MagicMock(return_value=NINE_B),
    )
    monkeypatch.setattr(scheduler, "call_content_service", seams.ccs)
    monkeypatch.setattr(scheduler, "add_task", seams.add_task)
    monkeypatch.setattr(scheduler, "record_affine_grpo_task_build", seams.record)
    monkeypatch.setattr(scheduler, "delete_task", seams.delete)
    monkeypatch.setattr(scheduler, "get_model_num_params", seams.params)
    monkeypatch.setattr(
        scheduler.tournament_sql,
        "get_tournament_with_created_at",
        AsyncMock(return_value=(MagicMock(), datetime(2027, 1, 4, 10, tzinfo=timezone.utc))),
    )
    return seams


def _once(fn):
    return fn.retry_with(stop=stop_after_attempt(1))


class TestCreation:
    async def test_a_fixed_task_is_pending_on_the_king_with_the_builds_files_and_record(self, monkeypatch):
        seams = _patch_creation(monkeypatch)

        task = await _once(scheduler.create_affine_quant_task)(
            MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT, tournament_id="tourn_x"
        )

        assert isinstance(task, QuantFixedRawTask) and is_affine_quant_task(task)
        assert task.status == TaskStatus.PENDING and task.upstream_task_id is None
        assert (task.model_id, task.ds, task.training_data, task.test_data) == (KING, DS, TRAIN_URL, TEST_URL)
        assert task.quant_spec == SPEC_FORMAT.spec() and task.model_params_count == NINE_B
        dataset_type = task.dataset_type
        assert isinstance(dataset_type, GrpoDatasetType)
        assert (dataset_type.field_prompt, dataset_type.extra_column) == ("prompt", "extra")
        assert dataset_type.system_prompt == synth_cst.AFFINE_GRPO_SYSTEM_PROMPT and len(dataset_type.reward_functions) == 1
        assert task.hours_to_complete == scheduler.quant_flat_hours(TaskType.QUANTFIXEDTASK, NINE_B, boss=True)
        (record,) = seams.record.await_args.args[:1]
        assert record.task_id == task.task_id and record.build_id == 17
        assert get_task_gpu_requirement(task).gpu_count == 2

    async def test_a_freeform_task_takes_its_tournaments_unit_and_budget(self, monkeypatch):
        _patch_creation(monkeypatch)

        task = await _once(scheduler.create_affine_quant_task)(
            MagicMock(), TaskType.QUANTFREEFORMTASK, model_id=KING, quant_format=None, tournament_id="tourn_x", nats_budget=0.1
        )

        assert isinstance(task, QuantFreeformRawTask) and is_affine_quant_task(task)
        assert task.penalty_unit.value == "nats"

    async def test_a_task_whose_build_cannot_be_recorded_is_deleted(self, monkeypatch):
        seams = _patch_creation(monkeypatch)
        seams.record.side_effect = RuntimeError("db down")

        with pytest.raises(RuntimeError, match="db down"):
            await _once(scheduler.create_affine_quant_task)(
                MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
            )
        seams.delete.assert_awaited_once()

    async def test_an_unsized_mirror_or_a_refused_build_creates_nothing(self, monkeypatch):
        seams = _patch_creation(monkeypatch)
        seams.params.return_value = 0
        with pytest.raises(ValueError, match="size"):
            await _once(scheduler.create_affine_quant_task)(
                MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
            )

        seams = _patch_creation(monkeypatch, _response(n_test=10))
        with pytest.raises(ValueError, match="test prompts"):
            await _once(scheduler.create_affine_quant_task)(
                MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
            )
        assert not seams.add_task.called

    @pytest.mark.parametrize("n_test", [data_cst.GRPO_ROLLOUT_TEST_SAMPLE_ROWS, synth_cst.AFFINE_QUANT_MIN_TEST_PROMPTS - 1])
    async def test_a_pool_without_room_for_the_calibration_prompts_creates_nothing(self, monkeypatch, n_test):
        """Prep takes the test sample and at least QUANT_CALIBRATION_MIN_ROWS more pool prompts; a build that cannot give
        both is refused at creation, not left to fail prep on every replacement."""
        seams = _patch_creation(monkeypatch, _response(n_test=n_test))

        with pytest.raises(ValueError, match="test prompts"):
            await _once(scheduler.create_affine_quant_task)(
                MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
            )
        assert not seams.add_task.called

    async def test_a_pool_with_room_for_both_is_used(self, monkeypatch):
        assert synth_cst.AFFINE_QUANT_MIN_TEST_PROMPTS == (
            data_cst.GRPO_ROLLOUT_TEST_SAMPLE_ROWS + data_cst.QUANT_CALIBRATION_MIN_ROWS
        )
        _patch_creation(monkeypatch, _response(n_test=synth_cst.AFFINE_QUANT_MIN_TEST_PROMPTS))

        task = await _once(scheduler.create_affine_quant_task)(
            MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
        )

        assert is_affine_quant_task(task)

    async def test_a_recreated_task_keeps_king_spec_and_size_on_the_current_build(self, monkeypatch):
        seams = _patch_creation(monkeypatch, _response(build_id=18, ds="affine-grpo:r000305:b96:build18"))
        old = _task(training_data="https://minio/old-train", test_data="https://minio/old-test")

        fresh = await scheduler.recreate_affine_quant_task(MagicMock(), old)

        assert is_affine_quant_task(fresh) and fresh.task_id != old.task_id and fresh.status == TaskStatus.PENDING
        assert (fresh.model_id, fresh.quant_spec, fresh.model_params_count) == (KING, old.quant_spec, NINE_B)
        assert (fresh.training_data, fresh.test_data, fresh.ds) == (TRAIN_URL, TEST_URL, "affine-grpo:r000305:b96:build18")
        assert seams.record.await_args.args[0].build_id == 18

    async def test_a_pinned_build_is_asked_for_by_id_and_never_recorded_stale(self, monkeypatch):
        """Like the Affine GRPO task, an Affine compression task takes the pinned build (the content service's worker
        that keeps the latest build fresh is off), and a pinned build is never refused or marked stale for its age."""
        days = synth_cst.AFFINE_GRPO_MAX_STALE_DAYS + 6
        seams = _patch_creation(monkeypatch, _response(checked_hours_ago=days * 24), pinned_build_id=17)

        task = await _once(scheduler.create_affine_quant_task)(
            MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
        )

        assert is_affine_quant_task(task)
        assert seams.ccs.await_args.kwargs["params"] == {"build_id": 17}
        record = seams.record.await_args.args[0]
        assert record.build_id == 17 and record.stale is False and record.check_age_hours > days * 24 - 1

    async def test_unpinned_a_build_checked_long_ago_is_recorded_stale(self, monkeypatch):
        hours = synth_cst.AFFINE_GRPO_MAX_CHECK_AGE_HOURS + 5
        seams = _patch_creation(monkeypatch, _response(checked_hours_ago=hours))

        await _once(scheduler.create_affine_quant_task)(
            MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
        )

        assert seams.ccs.await_args.kwargs["params"] is None
        assert seams.record.await_args.args[0].stale is True

    async def test_a_build_other_than_the_pinned_one_creates_nothing(self, monkeypatch):
        seams = _patch_creation(monkeypatch, pinned_build_id=8)  # answers build 17

        with pytest.raises(ValueError, match="answered build 17 for pinned Affine GRPO build 8"):
            await _once(scheduler.create_affine_quant_task)(
                MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
            )
        assert not seams.add_task.called

    async def test_an_affine_compression_task_is_an_affine_task_for_the_prize(self, monkeypatch):
        """The Affine task prize (scoring.tournaments.place_share) goes by is_affine_task, whose marker is the build
        record: the record an Affine compression task stores makes it an Affine task."""
        seams = _patch_creation(monkeypatch)
        task = await _once(scheduler.create_affine_quant_task)(
            MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT
        )
        stored = {seams.record.await_args.args[0].task_id: seams.record.await_args.args[0]}
        monkeypatch.setattr(affine_tasks, "get_affine_grpo_task_build", AsyncMock(side_effect=lambda tid, _db: stored.get(tid)))

        assert await affine_tasks.is_affine_task(task.task_id, MagicMock())
        assert not await affine_tasks.is_affine_task(uuid.uuid4(), MagicMock())


def _create_or_recreate(name: str):
    """create_affine_quant_task or recreate_affine_quant_task, with their own retry policy but no wait between tries."""
    fn = getattr(scheduler, name).retry_with(wait=wait_none())
    if name == "create_affine_quant_task":
        return lambda: fn(MagicMock(), TaskType.QUANTFIXEDTASK, model_id=KING, quant_format=SPEC_FORMAT)
    return lambda: fn(MagicMock(), _task())


@pytest.mark.parametrize("name", ["create_affine_quant_task", "recreate_affine_quant_task"])
class TestOnlyANetworkErrorIsRetried:
    async def test_a_network_error_is_retried(self, monkeypatch, name):
        seams = _patch_creation(monkeypatch)
        seams.ccs.side_effect = [httpx.ConnectError("content service unreachable"), _response()]

        task = await _create_or_recreate(name)()

        assert is_affine_quant_task(task) and seams.ccs.await_count == 2

    async def test_any_other_error_is_raised_at_once(self, monkeypatch, name):
        seams = _patch_creation(monkeypatch)
        seams.ccs.side_effect = [ValueError("build refused"), _response()]

        with pytest.raises(ValueError, match="build refused"):
            await _create_or_recreate(name)()
        assert seams.ccs.await_count == 1 and not seams.add_task.called


# ------------------------------------------------------------------------------------------------- the split


class TestSplit:
    def test_the_test_rows_are_the_ones_the_affine_grpo_task_would_draw(self):
        task_id = uuid.uuid4()
        pool = _pool(900)
        grpo = SimpleNamespace(task_id=task_id)

        sampled = preparation.sample_rollout_test_rows(grpo, Dataset.from_list(pool))
        indices = preparation.affine_quant_test_indices(task_id, len(pool))

        assert [pool[i]["prompt"] for i in indices] == sampled["prompt"]
        assert len(indices) == data_cst.GRPO_ROLLOUT_TEST_SAMPLE_ROWS
        assert indices == preparation.affine_quant_test_indices(task_id, len(pool))
        assert indices != preparation.affine_quant_test_indices(uuid.uuid4(), len(pool))

    def test_calibration_is_disjoint_from_test_by_row_and_by_prompt_and_seeded(self):
        task_id = uuid.uuid4()
        pool = _pool(2_000)
        test = preparation.affine_quant_test_indices(task_id, len(pool))
        # A later row repeating a test prompt must not calibrate.
        repeat = next(i for i in range(len(pool)) if i not in test)
        pool[repeat] = {**pool[repeat], "prompt": pool[test[0]]["prompt"]}

        calibration = preparation.affine_quant_calibration_indices(task_id, pool, test, "prompt", "extra")

        assert len(calibration) == data_cst.QUANT_CALIBRATION_MAX_ROWS and calibration == sorted(calibration)
        assert not set(calibration) & set(test) and repeat not in calibration
        assert not {pool[i]["prompt"] for i in calibration} & {pool[i]["prompt"] for i in test}
        assert calibration == preparation.affine_quant_calibration_indices(task_id, pool, test, "prompt", "extra")

    def test_a_small_pool_takes_every_eligible_row_and_too_small_a_pool_is_refused(self):
        task_id = uuid.uuid4()
        pool = _pool(data_cst.GRPO_ROLLOUT_TEST_SAMPLE_ROWS + 300)
        pool[-1] = {**pool[-1], "extra": json.dumps({"answer": None})}
        test = preparation.affine_quant_test_indices(task_id, len(pool))

        calibration = preparation.affine_quant_calibration_indices(task_id, pool, test, "prompt", "extra")

        assert len(calibration) == 300 - (1 if len(pool) - 1 not in test else 0)
        with pytest.raises(CalibrationUnavailableError):
            small = _pool(data_cst.GRPO_ROLLOUT_TEST_SAMPLE_ROWS + 10)
            preparation.affine_quant_calibration_indices(
                task_id, small, preparation.affine_quant_test_indices(task_id, len(small)), "prompt", "extra"
            )

    def test_a_calibration_row_is_the_system_prompt_the_prompt_and_the_boxed_answer(self):
        row = preparation.affine_calibration_chat_row(
            {"prompt": "What is 2 + 2?", "extra": '{"answer": "4"}'}, "prompt", "extra", "SYS"
        )

        assert row == {
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "\\boxed{4}"},
            ]
        }


# --------------------------------------------------------------------------------------------------- prep


def _fake_tokenizer(model_id: str) -> FakeTokenizer:
    assert model_id == KING
    return FakeTokenizer()


@pytest.fixture
def prep(monkeypatch, tmp_path):
    seams = SimpleNamespace(pool=_pool(1_200), uploads={}, copied=[], fresh_calls=[])

    async def fresh(task_id, keypair, psql_db):
        seams.fresh_calls.append(task_id)
        return AffineGrpoTaskData(
            build_id=17,
            train_url="https://fresh/train",
            test_url="https://fresh/test",
            train_sha256="t" * 64,
            test_sha256="p" * 64,
        )

    async def load(url, max_file_size_bytes=None, expected_sha256=None):
        assert (url, expected_sha256) == ("https://fresh/test", "p" * 64)
        return Dataset.from_list(seams.pool)

    async def copy(url, expected_sha256, object_suffix, what):
        seams.copied.append((url, expected_sha256))
        return "https://minio/affine_train.json"

    async def upload_rows(rows, object_suffix, what):
        seams.uploads[object_suffix] = rows
        return f"https://minio/{object_suffix}"

    async def download(url, save_path=None):
        path = os.path.join(save_path, "calibration.json")
        with open(path, "w") as f:
            json.dump(seams.uploads["affine_quant_calibration.json"], f)
        return path

    async def upload_file(path, bucket, object_name):
        shutil.copy(path, tmp_path / "calibration.jsonl")
        return "https://minio/quant_calibration_set.jsonl"

    monkeypatch.setattr(preparation, "fresh_affine_grpo_task_data", fresh)
    monkeypatch.setattr(preparation, "load_dataset_from_s3", load)
    monkeypatch.setattr(preparation, "_copy_checked_file", copy)
    monkeypatch.setattr(preparation, "_upload_json_rows", upload_rows)
    monkeypatch.setattr(requests, "download_s3_file", download)
    monkeypatch.setattr(requests, "upload_file_to_minio", upload_file)
    prepare_text_task = AsyncMock()
    monkeypatch.setattr(requests, "prepare_text_task", prepare_text_task)
    seams.prepare_text_task = prepare_text_task
    seams.calibration_file = tmp_path / "calibration.jsonl"
    return seams


class TestPrep:
    async def test_prep_writes_grpo_test_rows_the_train_file_and_a_published_calibration_set(self, prep):
        task = _task()
        dataset_type = task.dataset_type

        prepared = await requests.run_quant_task_prep(task, keypair=object(), psql_db=object(), tokenizer_loader=_fake_tokenizer)

        assert not prep.prepare_text_task.called and prep.fresh_calls == [task.task_id]
        assert prep.copied == [("https://fresh/train", "t" * 64)] and prepared.training_data == "https://minio/affine_train.json"
        test_rows = prep.uploads["affine_quant_test.json"]
        assert len(test_rows) == data_cst.GRPO_ROLLOUT_TEST_SAMPLE_ROWS
        assert prepared.test_data == "https://minio/affine_quant_test.json"
        eval_rows = rows_from_records(test_rows, dataset_type)
        assert eval_rows[0].extra["answer"] and all(row.prompt for row in eval_rows)
        calibration_rows = prep.uploads["affine_quant_calibration.json"]
        calibration_prompts = {row["messages"][1]["content"] for row in calibration_rows}
        assert not calibration_prompts & {row["prompt"] for row in test_rows}
        assert len(calibration_rows) == len(prep.pool) - len(test_rows)
        examples = load_examples(prep.calibration_file)
        assert prepared.calibration_data == "https://minio/quant_calibration_set.jsonl"
        assert prepared.calibration_n_examples == len(examples) == len(calibration_rows)
        assert prepared.calibration_fingerprint
        assert prepared.dataset_type == dataset_type and prepared.status == TaskStatus.LOOKING_FOR_NODES

    async def test_a_task_without_a_build_record_fails_prep_unchanged(self, prep, monkeypatch):
        monkeypatch.setattr(preparation, "fresh_affine_grpo_task_data", AsyncMock(return_value=None))
        task = _task()

        with pytest.raises(ValueError, match="no Affine build record"):
            await requests.run_quant_task_prep(task, keypair=object(), psql_db=object(), tokenizer_loader=_fake_tokenizer)
        assert task.test_data == TEST_URL and task.status == TaskStatus.PREPARING_DATA

    async def test_a_train_file_of_another_hash_is_a_fetch_error(self, monkeypatch, tmp_path):
        source = tmp_path / "train.json"
        source.write_text("[]")

        async def fetch(url, save_path=None):
            path = os.path.join(save_path, "train.json")
            shutil.copy(source, path)
            return path

        monkeypatch.setattr(preparation, "fetch_s3_file", fetch)
        upload = AsyncMock(return_value="https://minio/x")
        monkeypatch.setattr(preparation, "upload_file_to_minio", upload)

        with pytest.raises(preparation.DataFetchError, match="sha256"):
            await preparation._copy_checked_file("https://fresh/train", "0" * 64, "x.json", "Affine train file")
        assert not upload.called
        good = preparation._file_sha256(str(source))
        assert (
            await preparation._copy_checked_file("https://fresh/train", good, "x.json", "Affine train file") == "https://minio/x"
        )

    def test_a_grpo_task_is_not_an_affine_quant_task(self):
        grpo = GrpoRawTask(
            task_id=uuid.uuid4(),
            is_organic=False,
            status=TaskStatus.PENDING,
            model_id=KING,
            ds=DS,
            account_id=uuid.uuid4(),
            hours_to_complete=3.0,
            created_at=datetime(2027, 1, 4),
            field_prompt="prompt",
            reward_functions=scheduler.affine_quant_dataset_type().reward_functions,
        )
        assert not is_affine_quant_task(grpo)


# ------------------------------------------------------------------------------------------- a fetch that keeps failing


@pytest.fixture
def held_prep(monkeypatch):
    """_prep_task with a prep that cannot fetch its data, in memory: the stored statuses, the clock and the alert."""
    seams = SimpleNamespace(stored=[], clock=SimpleNamespace(now=1000.0), notify=AsyncMock())

    async def update_task(task, psql_db):
        seams.stored.append(task.status)
        return task

    prep = AsyncMock(side_effect=DataFetchError("content service unreachable"))
    monkeypatch.setattr(lifecycle_tasks.tasks_sql, "update_task", update_task)
    monkeypatch.setattr(lifecycle_tasks, "get_task_config", lambda task: SimpleNamespace(task_prep_function=prep))
    monkeypatch.setattr(lifecycle_tasks, "notify_evaluation_exception", seams.notify)
    monkeypatch.setattr(lifecycle_tasks.time, "monotonic", lambda: seams.clock.now)
    monkeypatch.setattr(lifecycle_tasks, "_PREP_FETCH_BACKOFF", {})
    return seams


PREP_CONFIG = SimpleNamespace(psql_db="db", keypair=None)


async def _prep_failing_fetches(task, times: int) -> None:
    for _ in range(times):
        await lifecycle_tasks._prep_task(task.model_copy(update={"status": TaskStatus.PENDING}), PREP_CONFIG)


class TestAFetchThatKeepsFailing:
    def test_the_bound_is_a_few_hours_of_backoff(self):
        waited = sum(lifecycle_tasks.prep_fetch_retry_delay_seconds(n) for n in range(1, AFFINE_FETCH_FAILURES))
        assert 2 * 3600 <= waited <= 4 * 3600

    async def test_an_affine_task_is_held_until_the_bound(self, held_prep):
        await _prep_failing_fetches(_task(), AFFINE_FETCH_FAILURES - 1)

        assert TaskStatus.PREP_TASK_FAILURE not in held_prep.stored and held_prep.stored[-1] == TaskStatus.PENDING

    async def test_at_the_bound_an_affine_task_fails_prep_and_alerts(self, held_prep):
        task = _task()

        await _prep_failing_fetches(task, AFFINE_FETCH_FAILURES)

        assert held_prep.stored[-1] == TaskStatus.PREP_TASK_FAILURE
        assert str(task.task_id) not in lifecycle_tasks._PREP_FETCH_BACKOFF
        assert "failed and replaced" in held_prep.notify.await_args.kwargs["context"]

    async def test_any_other_task_is_held_for_as_long_as_the_failure_lasts(self, held_prep):
        task = _task(dataset_type=InstructTextDatasetType(field_instruction="q", field_output="a"))
        assert not is_affine_quant_task(task)

        await _prep_failing_fetches(task, AFFINE_FETCH_FAILURES + 3)

        assert TaskStatus.PREP_TASK_FAILURE not in held_prep.stored and held_prep.stored[-1] == TaskStatus.PENDING
