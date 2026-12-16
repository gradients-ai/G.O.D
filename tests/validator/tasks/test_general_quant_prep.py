"""run_quant_task_prep on a general compression task: a keyed corpus draw, raw-text train rows, fixed-length windows."""

import json
import shutil
import uuid
from datetime import datetime

import pytest

from core.constants import credentials
from core.models.dataset_models import InstructTextDatasetType
from core.models.dataset_models import is_raw_text
from core.models.quant_models import QuantFormat
from core.models.task_models import TaskStatus
from tests.validator.tasks.test_general_corpus import SOURCES
from tests.validator.tasks.test_general_corpus import FakeReader
from validator.evaluation.quant_loss import load_examples
from validator.evaluation.quant_loss import quant_eval_set_fingerprint
from validator.tasks import general_corpus
from validator.tasks import requests
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import QuantFixedRawTask


WINDOW, N_TRAIN, N_TEST, N_CAL = 64, 30, 8, 4
DS = "general-quant:fineweb-edu:c4:tourn_abc:R2:0"
BOS = 1


class FakeTokenizer:
    vocab_size = 256
    context_len = None
    bos_token_id = BOS
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return ([BOS] if add_special_tokens else []) + [ord(c) for c in text]


class FakeDb:
    """Stands in for PSQLDB: the SQL module is patched, so it is only passed through."""


def _task(ds: str = DS) -> QuantFixedRawTask:
    return QuantFixedRawTask(
        task_id=uuid.uuid4(),
        is_organic=False,
        status=TaskStatus.PREPARING_DATA,
        model_id="org/base",
        ds=ds,
        account_id=uuid.uuid4(),
        hours_to_complete=2.0,
        created_at=datetime(2027, 1, 11),
        dataset_type=general_corpus.GENERAL_DATASET_TYPE,
        quant_spec=QuantFormat.W4A16_SYM_G128.spec(),
    )


@pytest.fixture
def seams(monkeypatch, tmp_path):
    uploaded: dict[str, str] = {}
    recorded: list[tuple] = []
    used: set[str] = set()

    async def upload(path, bucket, object_name):
        kind = object_name.split("_", 1)[1]
        shutil.copy(path, tmp_path / kind)
        uploaded[kind] = str(tmp_path / kind)
        return f'"https://minio/{kind}"'

    async def get_used(psql_db, exclude_task_id=None):
        return set(used)

    async def record(task_id, ds, hashes, psql_db):
        recorded.append((task_id, ds, hashes))

    monkeypatch.setattr(requests, "upload_file_to_minio", upload)
    monkeypatch.setattr(requests.general_draws_sql, "get_used_document_hashes", get_used)
    monkeypatch.setattr(requests.general_draws_sql, "record_general_draw", record)
    monkeypatch.setattr(credentials, "GENERAL_QUANT_CORPUS_SECRET", "secret")
    monkeypatch.setattr(general_corpus, "CORPUS_SOURCES", SOURCES)
    monkeypatch.setattr(general_corpus, "GENERAL_WINDOW_TOKENS", WINDOW)
    monkeypatch.setattr(general_corpus, "GENERAL_TRAIN_ROWS", N_TRAIN)
    monkeypatch.setattr(general_corpus, "GENERAL_TEST_WINDOWS", N_TEST)
    monkeypatch.setattr(general_corpus, "GENERAL_CALIBRATION_WINDOWS", N_CAL)

    class Seams:
        pass

    seams = Seams()
    seams.uploaded, seams.recorded, seams.used = uploaded, recorded, used
    return seams


async def _run(task, reader=None, tokenizer=None):
    return await requests.run_general_quant_task_prep(
        task,
        psql_db=FakeDb(),
        tokenizer_loader=lambda model_id: tokenizer or FakeTokenizer(),
        corpus_reader=reader or FakeReader(),
    )


async def test_run_quant_task_prep_routes_a_general_ds_to_the_general_prep(seams, monkeypatch):
    seen = []

    async def general(task, psql_db=None, tokenizer_loader=None):
        seen.append(task.ds)
        return task

    monkeypatch.setattr(requests, "run_general_quant_task_prep", general)
    await requests.run_quant_task_prep(_task(), psql_db=FakeDb(), tokenizer_loader=lambda model_id: FakeTokenizer())
    assert seen == [DS]


async def test_prep_publishes_raw_train_rows_and_exact_windows(seams):
    task = await _run(_task())

    assert task.status == TaskStatus.LOOKING_FOR_NODES
    assert is_raw_text(task.dataset_type)
    assert task.dataset_type == InstructTextDatasetType(field_instruction="text", field_output=None)
    assert task.training_data == "https://minio/train_data.json"
    assert task.test_data == "https://minio/quant_eval_set.jsonl"
    assert task.calibration_data == "https://minio/quant_calibration_set.jsonl"

    train = json.load(open(seams.uploaded["train_data.json"]))
    assert len(train) == N_TRAIN
    assert all(set(row) == {"text"} and row["text"].startswith("edu") for row in train)

    test = load_examples(seams.uploaded["quant_eval_set.jsonl"])
    calibration = load_examples(seams.uploaded["quant_calibration_set.jsonl"])
    assert (len(test), len(calibration)) == (N_TEST, N_CAL)
    for example in test + calibration:
        assert len(example.input_ids) == WINDOW
        assert example.input_ids[0] == BOS and example.labels == example.input_ids
    assert task.calibration_n_examples == N_CAL
    assert task.calibration_fingerprint == quant_eval_set_fingerprint(calibration)


async def test_first_half_is_the_primary_corpus_and_second_half_the_secondary(seams):
    await _run(_task())

    def corpus(example) -> str:
        return "".join(chr(token) for token in example.input_ids[1:4])

    test = load_examples(seams.uploaded["quant_eval_set.jsonl"])
    calibration = load_examples(seams.uploaded["quant_calibration_set.jsonl"])
    assert [corpus(e) for e in test] == ["edu"] * (N_TEST // 2) + ["c4s"] * (N_TEST // 2)
    assert [corpus(e) for e in calibration] == ["edu"] * (N_CAL // 2) + ["c4s"] * (N_CAL // 2)


async def test_a_retry_of_the_same_attempt_rebuilds_the_same_sets_and_a_new_attempt_does_not(seams):
    await _run(_task())
    first = open(seams.uploaded["quant_eval_set.jsonl"]).read()
    await _run(_task())
    assert open(seams.uploaded["quant_eval_set.jsonl"]).read() == first
    await _run(_task(DS[:-1] + "1"))
    assert open(seams.uploaded["quant_eval_set.jsonl"]).read() != first


async def test_the_draw_is_recorded_and_earlier_documents_are_skipped(seams):
    task = await _run(_task())
    ((task_id, ds, hashes),) = seams.recorded
    assert (task_id, ds) == (task.task_id, DS)
    assert len(hashes) == len(set(hashes)) >= N_TRAIN + N_TEST + N_CAL

    seams.used.update(hashes)
    await _run(_task())
    assert set(seams.recorded[1][2]).isdisjoint(hashes)


async def test_documents_that_tokenise_short_fail_prep_and_leave_the_task_unchanged(seams):
    class SparseTokenizer(FakeTokenizer):
        def encode(self, text: str, add_special_tokens: bool) -> list[int]:
            return [ord("a")] * 10

    task = _task()
    with pytest.raises(ValueError, match="tokenise short"):
        await _run(task, tokenizer=SparseTokenizer())
    assert task.status == TaskStatus.PREPARING_DATA and task.test_data is None
    assert seams.recorded == []


async def test_a_missing_secret_holds_the_task_for_a_retry(seams, monkeypatch):
    """A validator setup fault: DataFetchError keeps the task PENDING (a ValueError would have it replaced, every time)."""
    monkeypatch.setattr(credentials, "GENERAL_QUANT_CORPUS_SECRET", None)
    with pytest.raises(DataFetchError, match="GENERAL_QUANT_CORPUS_SECRET"):
        await _run(_task())


async def test_an_unreadable_corpus_is_a_fetch_error_and_a_short_shard_a_prep_failure(seams):
    class BrokenReader:
        def documents(self, source, shard, start):
            raise general_corpus.GeneralCorpusReadError("hub is down")
            yield

    with pytest.raises(DataFetchError, match="hub is down"):
        await _run(_task(), reader=BrokenReader())
    with pytest.raises(ValueError, match="usable documents"):
        await _run(_task(), reader=FakeReader(short_every=1))


async def test_a_model_context_shorter_than_the_window_fails_prep(seams):
    tokenizer = FakeTokenizer()
    tokenizer.context_len = WINDOW
    with pytest.raises(ValueError, match="window"):
        await _run(_task(), tokenizer=tokenizer)
