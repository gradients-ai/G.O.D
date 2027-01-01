"""Data prep of a classification lineage task: it refetches its recorded chunk at fresh urls, checks each file against the
chunk's sha256, and asserts every output is one token of the lineage seed's tokenizer (tokenize_instruct), without
re-splitting the given files."""

import hashlib
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.dataset_models import FileFormat
from core.models.task_models import TaskType
from validator.tasks.datasets import classification_data
from validator.tasks.datasets import preparation
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import InstructTextRawTask
from validator.tournament import classification as cls_cst


LINEAGE, SEED = cls_cst.round_three_lineage()
LABEL = "c0"
FRESH_TRAIN = "https://s3/fresh-train.json?X-Amz-Signature=fresh"
FRESH_TEST = "https://s3/fresh-test.json?X-Amz-Signature=fresh"
N_TRAIN, N_TEST = 40, 10


class WordTokenizer:
    """Stub seed tokenizer: one id per whitespace-separated word, BOS prepended with special tokens."""

    bos_token_id = 1
    eos_token_id = 2
    vocab_size = 1000
    context_len = 4096

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        ids = [10 + len(word) for word in text.split()]
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def chat_labeller(self, chat_template):
        raise NotImplementedError


def _rows(n: int, outputs: list[str]) -> list[dict]:
    return [
        {
            "instruction": f"Is text {i} a refund request?\nAnswer yes or no.",
            "input": f"text {i}\nAnswer:",
            "output": outputs[i % len(outputs)],
        }
        for i in range(n)
    ]


def _task() -> InstructTextRawTask:
    return InstructTextRawTask.model_construct(
        task_id=uuid.uuid4(),
        model_id=SEED,
        ds=cls_cst.classification_ds(LINEAGE, LABEL),
        is_organic=False,
        task_type=TaskType.INSTRUCTTEXTTASK,
        training_start_point=TrainingStartPoint.CONTINUOUS_SFT,
        file_format=FileFormat.S3,
        training_data="https://s3/stale-train.json",
        test_data="https://s3/stale-test.json",
        field_system=None,
        field_instruction="instruction",
        field_input="input",
        field_output="output",
        carve_calibration=False,
        augmentation_config=None,
    )


class Chunk:
    def __init__(self, train_outputs=("yes", "no"), test_outputs=("yes", "no")):
        self.files = {
            FRESH_TRAIN: json.dumps(_rows(N_TRAIN, list(train_outputs))).encode(),
            FRESH_TEST: json.dumps(_rows(N_TEST, list(test_outputs))).encode(),
        }
        self.train_sha256 = hashlib.sha256(self.files[FRESH_TRAIN]).hexdigest()
        self.test_sha256 = hashlib.sha256(self.files[FRESH_TEST]).hexdigest()
        self.fetched: list[str] = []

    def response(self) -> dict:
        return {
            "chunk_index": 0,
            "ds": LABEL,
            "train_s3_url": FRESH_TRAIN,
            "test_s3_url": FRESH_TEST,
            "train_sha256": self.train_sha256,
            "test_sha256": self.test_sha256,
            "chunks_total": 12,
            "chunks_remaining": 11,
            "report": {"train_rows": N_TRAIN, "test_rows": N_TEST, "tokenizer_repo": SEED},
        }


@pytest.fixture
def prep(monkeypatch, tmp_path):
    """prepare_text_task with the content service, S3, the seed tokenizer and the upload stubbed."""
    state = SimpleNamespace(chunk=Chunk(), uploaded=None)

    async def fetch_s3_file(url, save_path=None):
        state.chunk.fetched.append(url)
        path = tmp_path / f"{len(state.chunk.fetched)}.json"
        path.write_bytes(state.chunk.files[url])
        return str(path)

    async def call_content_service(endpoint, keypair, params=None):
        assert params == {"lineage": LINEAGE, "train_index": 0}
        return state.chunk.response()

    async def upload(task, train_ds, test_ds, *args, **kwargs):
        state.uploaded = (train_ds, test_ds)
        return preparation.PreparedTextSplit(train_url="https://s3/prepped-train", test_url="https://s3/prepped-test")

    record = SimpleNamespace(lineage=LINEAGE, train_index=0)
    monkeypatch.setattr(preparation, "fetch_s3_file", fetch_s3_file)
    monkeypatch.setattr(classification_data, "call_content_service", call_content_service)
    monkeypatch.setattr(classification_data, "get_continuous_sft_task_chunk", AsyncMock(return_value=record))
    monkeypatch.setattr(classification_data, "load_seed_tokenizer", lambda seed: WordTokenizer())
    monkeypatch.setattr(preparation, "_process_and_upload_datasets", upload)
    monkeypatch.setattr(preparation.cst, "MINIMUM_DATASET_ROWS", 1)
    monkeypatch.setattr(cls_cst, "CLASSIFICATION_MIN_TRAIN_ROWS", N_TRAIN)
    monkeypatch.setattr(cls_cst, "CLASSIFICATION_MIN_TEST_ROWS", N_TEST)
    return state


async def test_a_clean_chunk_is_prepped_from_fresh_urls_and_not_re_split(prep):
    task = _task()

    split = await preparation.prepare_text_task(task, keypair="keypair", psql_db="db")

    assert split.train_url == "https://s3/prepped-train"
    assert prep.chunk.fetched == [FRESH_TRAIN, FRESH_TEST]
    train_ds, test_ds = prep.uploaded
    assert (len(train_ds), len(test_ds)) == (N_TRAIN, N_TEST)
    assert set(train_ds["output"]) == {"yes", "no"}


async def test_a_file_of_another_sha256_fails_prep(prep):
    prep.chunk.test_sha256 = "0" * 64

    with pytest.raises(DataFetchError, match="sha256"):
        await preparation.prepare_text_task(_task(), keypair="keypair", psql_db="db")
    assert prep.uploaded is None


async def test_a_two_token_output_fails_prep(prep):
    prep.chunk = Chunk(test_outputs=("yes", "not sure"))

    with pytest.raises(ValueError, match="not one token") as raised:
        await preparation.prepare_text_task(_task(), keypair="keypair", psql_db="db")
    assert "'not sure': 2 tokens" in str(raised.value)
    assert prep.uploaded is None


async def test_an_empty_output_fails_prep(prep):
    prep.chunk = Chunk(train_outputs=("yes", ""))

    with pytest.raises(ValueError, match="not one token"):
        await preparation.prepare_text_task(_task(), keypair="keypair", psql_db="db")


async def test_a_chunk_under_its_floors_fails_prep(prep, monkeypatch):
    monkeypatch.setattr(cls_cst, "CLASSIFICATION_MIN_TRAIN_ROWS", N_TRAIN + 1)

    with pytest.raises(ValueError, match="under the floors"):
        await preparation.prepare_text_task(_task(), keypair="keypair", psql_db="db")


async def test_a_chunk_now_served_under_another_label_fails_prep(prep):
    response = prep.chunk.response()
    prep.chunk.response = lambda: {**response, "ds": "c0-rebuilt"}

    with pytest.raises(ValueError, match="now serves chunk 0"):
        await preparation.prepare_text_task(_task(), keypair="keypair", psql_db="db")
    assert prep.chunk.fetched == []


@pytest.mark.parametrize("keypair, psql_db", [(None, "db"), ("keypair", None)])
async def test_prep_never_falls_back_to_the_stored_urls(prep, keypair, psql_db):
    with pytest.raises(ValueError, match="needs the content service"):
        await preparation.prepare_text_task(_task(), keypair=keypair, psql_db=psql_db)
    assert prep.chunk.fetched == []


def test_single_token_check_counts_the_answer_and_eos():
    classification_data.check_single_token_outputs(WordTokenizer(), ["A", "B", "7", "yes"])
    with pytest.raises(ValueError, match="1 classification output"):
        classification_data.check_single_token_outputs(WordTokenizer(), ["A", "A B"])
