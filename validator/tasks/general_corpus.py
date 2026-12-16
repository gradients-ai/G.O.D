"""Draws of general web text for general compression tasks.

A general task trains on raw text from one general corpus (the primary) and is scored on fixed-length windows, half
from held-out documents of the primary and half from a second corpus (the secondary) the entrant gets no train rows
from. Calibration rows are split the same way.

Which shards and documents a task gets is decided by HMAC-SHA256 under a fresh random key drawn at each prep and never
stored, so nobody can rebuild the test set from the public corpora. The corpus pair of a slot is not hidden (the task's
ds label names it) and is a plain hash of tournament and slot, so a replacement keeps it.

Pure Python: the corpus is read through CorpusReader, so tests inject a fake. The real reader (HfCorpusReader) streams
pinned revisions from the Hugging Face hub and imports its dependencies lazily.

Splits never share a document: train, test and calibration come from different shards where the corpus has enough,
and every document is checked by exact hash. Near-duplicates are caught by normalised 13-gram overlap: a held-out
document that shares a 13-gram with an earlier held-out document is dropped, a train document that shares one with
any held-out document is dropped, and any document that shares one with the public benchmark texts (WikiText-2 test,
the head of C4 validation) is dropped, so offline benchmark numbers of a tournament model stay clean.
"""

import hashlib
import hmac
import re
import secrets
from collections.abc import Iterable
from collections.abc import Iterator
from enum import Enum
from typing import Protocol

from pydantic import BaseModel
from pydantic import ConfigDict

from core.models.dataset_models import InstructTextDatasetType


class GeneralCorpus(str, Enum):
    FINEWEB_EDU = "fineweb-edu"
    FINEWEB = "fineweb"
    C4 = "c4"
    WIKIPEDIA = "wikipedia"


PRIMARY_CORPORA = (GeneralCorpus.FINEWEB_EDU, GeneralCorpus.FINEWEB)
SECONDARY_CORPORA = (GeneralCorpus.C4, GeneralCorpus.WIKIPEDIA)


class ShardKind(str, Enum):
    PARQUET = "parquet"  # read one row group at a time
    JSONL_GZ = "jsonl_gz"  # one JSON object per line, streamed


class CorpusSource(BaseModel):
    """Where one corpus lives on the hub. The revision is pinned: a moved branch must never change a draw."""

    model_config = ConfigDict(frozen=True)

    repo: str
    revision: str
    shard_template: str  # formatted with the shard index
    n_shards: int
    kind: ShardKind
    text_column: str = "text"

    def shard_path(self, shard: int) -> str:
        return self.shard_template.format(shard)


CORPUS_SOURCES: dict[GeneralCorpus, CorpusSource] = {
    GeneralCorpus.FINEWEB_EDU: CorpusSource(
        repo="HuggingFaceFW/fineweb-edu",
        revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        shard_template="sample/10BT/{:03d}_00000.parquet",
        n_shards=14,
        kind=ShardKind.PARQUET,
    ),
    GeneralCorpus.FINEWEB: CorpusSource(
        repo="HuggingFaceFW/fineweb",
        revision="9bb295ddab0e05d785b879661af7260fed5140fc",
        shard_template="sample/10BT/{:03d}_00000.parquet",
        n_shards=15,
        kind=ShardKind.PARQUET,
    ),
    GeneralCorpus.C4: CorpusSource(
        repo="allenai/c4",
        revision="1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
        shard_template="en/c4-train.{:05d}-of-01024.json.gz",
        n_shards=1024,
        kind=ShardKind.JSONL_GZ,
    ),
    GeneralCorpus.WIKIPEDIA: CorpusSource(
        repo="wikimedia/wikipedia",
        revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        shard_template="20231101.en/train-{:05d}-of-00041.parquet",
        n_shards=41,
        kind=ShardKind.PARQUET,
    ),
}

# Public benchmark texts no drawn document may overlap: the two sets compression papers report perplexity on.
BENCHMARK_WIKITEXT2_TEST = CorpusSource(
    repo="Salesforce/wikitext",
    revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    shard_template="wikitext-2-raw-v1/test-00000-of-00001.parquet",
    n_shards=1,
    kind=ShardKind.PARQUET,
)
BENCHMARK_C4_VALIDATION = CorpusSource(
    repo="allenai/c4",
    revision="1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
    shard_template="en/c4-validation.{:05d}-of-00008.json.gz",
    n_shards=1,
    kind=ShardKind.JSONL_GZ,
)
# The usual C4 perplexity protocol reads only the first 1,100 documents of validation shard 0.
BENCHMARK_C4_VALIDATION_DOCS = 1100

GENERAL_DS_PREFIX = "general-quant"

GENERAL_WINDOW_TOKENS = 2048
GENERAL_TRAIN_ROWS = 8192
GENERAL_TRAIN_CHUNK_CHARS = 10_000  # a train row is the first this many characters of a document at least this long
GENERAL_TEST_WINDOWS = 512  # half primary, half secondary
GENERAL_CALIBRATION_WINDOWS = 128  # half primary, half secondary
# A held-out document must be this long so its first GENERAL_WINDOW_TOKENS - 1 tokens exist for any listed tokenizer
# (under 5.9 characters a token); only its first this many characters are kept.
GENERAL_HELD_OUT_MIN_CHARS = 12_000
# Held-out documents drawn per window needed: the spare ones replace documents that tokenise short.
GENERAL_HELD_OUT_OVERDRAW = 1.25
GENERAL_NGRAM_WORDS = 13
GENERAL_TEXT_COLUMN = "text"
# How the validator reads a document when it cuts test and calibration windows: raw text in one column, no output
# column (the completion convention). Never handed to a miner.
GENERAL_DATASET_TYPE = InstructTextDatasetType(field_instruction=GENERAL_TEXT_COLUMN, field_output=None)
# What a general task hands the trainer: instruct rows that every instruct-reading script can train on (WanderingWeights,
# 2026-12-16: a script that needs an output column read no raw-text rows). The instruction is the document's first word
# and the output the rest, so instruction + output is the document's text exactly.
GENERAL_TRAIN_INSTRUCTION_COLUMN = "instruction"
GENERAL_TRAIN_OUTPUT_COLUMN = "output"
GENERAL_TRAIN_DATASET_TYPE = InstructTextDatasetType(
    field_instruction=GENERAL_TRAIN_INSTRUCTION_COLUMN, field_output=GENERAL_TRAIN_OUTPUT_COLUMN
)
_FIRST_WORD = re.compile(r"\S+")


def general_train_row(text: str) -> dict[str, str] | None:
    """The train row of one document: its first word as the instruction, everything after it (leading whitespace
    included) as the output. None when the text has no word, or nothing after its first word."""
    match = _FIRST_WORD.search(text)
    if match is None or not text[match.end() :].strip():
        return None
    return {GENERAL_TRAIN_INSTRUCTION_COLUMN: text[: match.end()], GENERAL_TRAIN_OUTPUT_COLUMN: text[match.end() :]}


class GeneralCorpusError(Exception):
    """The draw could not be built (a shard ran out of usable documents, or the corpus could not be read)."""


class GeneralCorpusReadError(GeneralCorpusError):
    """The corpus could not be fetched or parsed: worth a retry, unlike a shard that ran out of documents."""


class GeneralQuantDs(BaseModel):
    """What a general task's `ds` label names: the corpora and the public part of the draw key."""

    primary: GeneralCorpus
    secondary: GeneralCorpus
    tournament_id: str
    slot: str
    attempt: int

    @property
    def draw_key(self) -> str:
        return f"{self.tournament_id}:{self.slot}:{self.attempt}"

    def label(self) -> str:
        return ":".join(
            [GENERAL_DS_PREFIX, self.primary.value, self.secondary.value, self.tournament_id, self.slot, str(self.attempt)]
        )

    def next_attempt(self) -> "GeneralQuantDs":
        return self.model_copy(update={"attempt": self.attempt + 1})


def is_general_quant_ds(ds: str | None) -> bool:
    return bool(ds) and ds.startswith(GENERAL_DS_PREFIX + ":")


def parse_general_quant_ds(ds: str) -> GeneralQuantDs:
    parts = ds.split(":")
    if len(parts) != 6 or parts[0] != GENERAL_DS_PREFIX:
        raise ValueError(f"not a general compression ds label: {ds!r}")
    return GeneralQuantDs(
        primary=GeneralCorpus(parts[1]),
        secondary=GeneralCorpus(parts[2]),
        tournament_id=parts[3],
        slot=parts[4],
        attempt=int(parts[5]),
    )


def _hmac_int(secret: bytes, message: str) -> int:
    return int.from_bytes(hmac.new(secret, message.encode(), hashlib.sha256).digest(), "big")


def new_draw_key() -> bytes:
    """A fresh random key for one draw. Never stored: the drawn rows are what is kept."""
    return secrets.token_bytes(32)


def pick_corpora(tournament_id: str, slot: str) -> tuple[GeneralCorpus, GeneralCorpus]:
    """The (primary, secondary) pair of a slot: fixed for the tournament and slot, so a replacement keeps it. Not secret:
    the task's ds label names the pair."""
    primary = PRIMARY_CORPORA[_hmac_int(b"general-quant", f"{tournament_id}:{slot}:primary") % len(PRIMARY_CORPORA)]
    secondary = SECONDARY_CORPORA[_hmac_int(b"general-quant", f"{tournament_id}:{slot}:secondary") % len(SECONDARY_CORPORA)]
    return primary, secondary


def shard_order(secret: bytes, draw_key: str, corpus: GeneralCorpus, n_shards: int) -> list[int]:
    """Every shard of the corpus in the keyed order of this draw: purposes take different shards from its head."""
    return sorted(range(n_shards), key=lambda shard: _hmac_int(secret, f"{draw_key}:{corpus.value}:shard:{shard}"))


def start_fraction(secret: bytes, draw_key: str, corpus: GeneralCorpus, purpose: str) -> float:
    """Where in its shard a purpose starts reading, as a fraction of the shard."""
    return (_hmac_int(secret, f"{draw_key}:{corpus.value}:start:{purpose}") % 1_000_000) / 1_000_000


class CorpusReader(Protocol):
    def documents(self, source: CorpusSource, shard: int, start: float) -> Iterator[str]:
        """Every document of the shard once, in file order from the fractional position `start`, wrapping at the end."""
        ...


_WORD = re.compile(r"[a-z0-9]+")


def document_hash(text: str) -> str:
    """Identity of a document across draws: its whitespace- and case-normalised text."""
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()[:32]


def ngram_keys(text: str, n: int = GENERAL_NGRAM_WORDS) -> set[int]:
    """Hashes of the text's normalised word n-grams (lower-case alphanumeric runs). Process-local: never store them."""
    words = _WORD.findall(text.lower())
    return {hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


class GeneralDoc(BaseModel):
    text: str
    hash: str


class GeneralDraw(BaseModel):
    """One task's rows before tokenisation. Held-out lists carry spare documents (GENERAL_HELD_OUT_OVERDRAW)."""

    train: list[GeneralDoc]
    test_primary: list[GeneralDoc]
    test_secondary: list[GeneralDoc]
    calibration_primary: list[GeneralDoc]
    calibration_secondary: list[GeneralDoc]

    def document_hashes(self) -> list[str]:
        groups = [self.train, self.test_primary, self.test_secondary, self.calibration_primary, self.calibration_secondary]
        return [doc.hash for group in groups for doc in group]


class _Taken:
    """What the draw has used so far: exact hashes (with every earlier draw's) and the held-out and benchmark n-grams."""

    def __init__(self, used_hashes: Iterable[str], benchmark_ngrams: set[int]):
        self.hashes = set(used_hashes)
        self.ngrams = set(benchmark_ngrams)


def _collect(
    documents: Iterator[str], n: int, min_chars: int, keep_chars: int, taken: _Taken, hold_out: bool, what: str
) -> list[GeneralDoc]:
    """The first `n` usable documents: long enough, never used, and sharing no n-gram with held-out or benchmark text.

    Only the kept prefix is checked and (for held-out documents) recorded: it is the only text any split carries.
    """
    kept: list[GeneralDoc] = []
    for text in documents:
        if len(kept) == n:
            break
        if not isinstance(text, str) or len(text) < min_chars:
            continue
        digest = document_hash(text)
        if digest in taken.hashes:
            continue
        prefix = text[:keep_chars]
        keys = ngram_keys(prefix)
        if not keys.isdisjoint(taken.ngrams):
            continue
        taken.hashes.add(digest)
        if hold_out:
            taken.ngrams |= keys
        kept.append(GeneralDoc(text=prefix, hash=digest))
    if len(kept) < n:
        raise GeneralCorpusError(f"general corpus draw: only {len(kept)} of {n} usable documents for {what}")
    return kept


def held_out_docs_needed(n_windows: int) -> int:
    return int(n_windows * GENERAL_HELD_OUT_OVERDRAW) + 1


def build_general_draw(
    ds: GeneralQuantDs,
    secret: bytes,
    reader: CorpusReader,
    used_hashes: Iterable[str] = (),
    benchmark_texts: Iterable[str] = (),
    n_train: int = GENERAL_TRAIN_ROWS,
    n_test: int = GENERAL_TEST_WINDOWS,
    n_calibration: int = GENERAL_CALIBRATION_WINDOWS,
    sources: dict[GeneralCorpus, CorpusSource] | None = None,
) -> GeneralDraw:
    """The task's rows: deterministic for one (key, ds); prep passes a fresh random key (new_draw_key) each time.

    Held-out documents are drawn first, so the train rows are the ones filtered against them. `used_hashes` are the
    documents of every earlier draw: none is drawn again, so a past train row is never a later test row.
    """
    if not secret:
        raise GeneralCorpusError("general corpus draw: no draw key given")
    if ds.primary == ds.secondary:
        raise GeneralCorpusError(f"general corpus draw: primary and secondary are both {ds.primary.value}")
    sources = sources or CORPUS_SOURCES
    benchmark_ngrams: set[int] = set()
    for text in benchmark_texts:
        benchmark_ngrams |= ngram_keys(text)
    taken = _Taken(used_hashes, benchmark_ngrams)

    def held_out(corpus: GeneralCorpus, shard: int, purpose: str, n_windows: int) -> list[GeneralDoc]:
        source = sources[corpus]
        start = start_fraction(secret, ds.draw_key, corpus, purpose)
        return _collect(
            reader.documents(source, shard, start),
            held_out_docs_needed(n_windows),
            GENERAL_HELD_OUT_MIN_CHARS,
            GENERAL_HELD_OUT_MIN_CHARS,
            taken,
            hold_out=True,
            what=f"{purpose} from {corpus.value}",
        )

    primary_shards = shard_order(secret, ds.draw_key, ds.primary, sources[ds.primary].n_shards)
    secondary_shards = shard_order(secret, ds.draw_key, ds.secondary, sources[ds.secondary].n_shards)
    # Different shards per purpose where the corpus has them; a one-shard corpus relies on the hash and n-gram checks.
    train_shard, test_shard, calibration_shard = (primary_shards * 3)[:3]
    secondary_test_shard, secondary_calibration_shard = (secondary_shards * 2)[:2]

    test_primary = held_out(ds.primary, test_shard, "test", n_test // 2)
    test_secondary = held_out(ds.secondary, secondary_test_shard, "test", n_test - n_test // 2)
    calibration_primary = held_out(ds.primary, calibration_shard, "calibration", n_calibration // 2)
    calibration_secondary = held_out(ds.secondary, secondary_calibration_shard, "calibration", n_calibration - n_calibration // 2)
    train = _collect(
        reader.documents(sources[ds.primary], train_shard, start_fraction(secret, ds.draw_key, ds.primary, "train")),
        n_train,
        GENERAL_TRAIN_CHUNK_CHARS,
        GENERAL_TRAIN_CHUNK_CHARS,
        taken,
        hold_out=False,
        what=f"train from {ds.primary.value}",
    )
    return GeneralDraw(
        train=train,
        test_primary=test_primary,
        test_secondary=test_secondary,
        calibration_primary=calibration_primary,
        calibration_secondary=calibration_secondary,
    )


class HfCorpusReader:
    """Streams pinned corpus shards from the Hugging Face hub: parquet by row group over range requests, gzipped JSON
    lines by download to a temporary file. Blocking: call it from a worker thread."""

    def _open(self, source: CorpusSource, shard: int):
        from huggingface_hub import HfFileSystem

        from core.constants.credentials import HUGGINGFACE_TOKEN

        # The validator's token: anonymous reads share a much lower rate limit.
        path = f"datasets/{source.repo}@{source.revision}/{source.shard_path(shard)}"
        return HfFileSystem(token=HUGGINGFACE_TOKEN or None).open(path, "rb")

    def _parquet_documents(self, source: CorpusSource, shard: int, start: float) -> Iterator[str]:
        import pyarrow.parquet as pq

        with self._open(source, shard) as handle:
            parquet = pq.ParquetFile(handle)
            n_groups = parquet.metadata.num_row_groups
            first = min(int(start * n_groups), n_groups - 1)
            for offset in range(n_groups):
                group = parquet.read_row_group((first + offset) % n_groups, columns=[source.text_column])
                yield from group.column(source.text_column).to_pylist()

    def _jsonl_documents(self, source: CorpusSource, shard: int, start: float) -> Iterator[str]:
        import gzip
        import json
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = f"{temp_dir}/shard.json.gz"
            with self._open(source, shard) as remote, open(local_path, "wb") as local:
                shutil.copyfileobj(remote, local, length=8 * 1024 * 1024)
            with gzip.open(local_path, "rt", encoding="utf-8") as lines:
                n_lines = sum(1 for _ in lines)
            first = min(int(start * n_lines), max(n_lines - 1, 0))
            for begin, end in ((first, n_lines), (0, first)):
                with gzip.open(local_path, "rt", encoding="utf-8") as lines:
                    for index, line in enumerate(lines):
                        if index >= end:
                            break
                        if index >= begin:
                            yield json.loads(line).get(source.text_column)

    def documents(self, source: CorpusSource, shard: int, start: float) -> Iterator[str]:
        try:
            if source.kind == ShardKind.PARQUET:
                yield from self._parquet_documents(source, shard, start)
            else:
                yield from self._jsonl_documents(source, shard, start)
        except GeneralCorpusError:
            raise
        except Exception as e:  # noqa: BLE001 - hub and parse errors all mean the corpus could not be read
            raise GeneralCorpusReadError(
                f"general corpus draw: could not read {source.repo} shard {shard}: {type(e).__name__}: {e}"
            ) from e

    def benchmark_texts(self) -> list[str]:
        """WikiText-2 test as one text, and the head of C4 validation the perplexity protocol reads."""
        wikitext = "\n".join(text for text in self.documents(BENCHMARK_WIKITEXT2_TEST, 0, 0.0) if text)
        c4 = []
        for text in self.documents(BENCHMARK_C4_VALIDATION, 0, 0.0):
            if len(c4) == BENCHMARK_C4_VALIDATION_DOCS:
                break
            c4.append(text)
        return [wikitext, *c4]
