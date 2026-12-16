"""General corpus draws with a fake reader: determinism, disjoint splits, duplicate and benchmark filtering, the 50/50 mix."""

import random

import pytest

from validator.tasks.general_corpus import GENERAL_HELD_OUT_MIN_CHARS
from validator.tasks.general_corpus import GENERAL_TRAIN_CHUNK_CHARS
from validator.tasks.general_corpus import CorpusSource
from validator.tasks.general_corpus import GeneralCorpus
from validator.tasks.general_corpus import GeneralCorpusError
from validator.tasks.general_corpus import GeneralQuantDs
from validator.tasks.general_corpus import ShardKind
from validator.tasks.general_corpus import build_general_draw
from validator.tasks.general_corpus import general_train_row
from validator.tasks.general_corpus import held_out_docs_needed
from validator.tasks.general_corpus import is_general_quant_ds
from validator.tasks.general_corpus import ngram_keys
from validator.tasks.general_corpus import parse_general_quant_ds
from validator.tasks.general_corpus import pick_corpora
from validator.tasks.general_corpus import shard_order


SECRET = b"test-key"
DS = GeneralQuantDs(
    primary=GeneralCorpus.FINEWEB_EDU, secondary=GeneralCorpus.C4, tournament_id="tourn_abc", slot="R2", attempt=0
)
N_TRAIN, N_TEST, N_CAL = 40, 16, 8
DOCS_PER_SHARD = 200


def _source(name: str, n_shards: int) -> CorpusSource:
    return CorpusSource(repo=name, revision="rev", shard_template="s{}", n_shards=n_shards, kind=ShardKind.PARQUET)


SOURCES = {
    GeneralCorpus.FINEWEB_EDU: _source("edu", 4),
    GeneralCorpus.FINEWEB: _source("web", 4),
    GeneralCorpus.C4: _source("c4", 3),
    GeneralCorpus.WIKIPEDIA: _source("wiki", 3),
}


def _doc(repo: str, shard: int, index: int, length: int = GENERAL_HELD_OUT_MIN_CHARS + 500) -> str:
    """A long document of words unique to it, so no two fake documents share a 13-gram."""
    words = []
    position = 0
    size = 0
    while size < length:
        word = f"{repo}s{shard}d{index}w{position}"
        words.append(word)
        size += len(word) + 1
        position += 1
    return " ".join(words)


class FakeReader:
    def __init__(self, extra: dict[tuple[str, int], list[str]] | None = None, short_every: int = 3):
        self.extra = extra or {}
        self.short_every = short_every
        self.reads: list[tuple[str, int]] = []

    def shard_documents(self, source: CorpusSource, shard: int) -> list[str]:
        documents = []
        for index in range(DOCS_PER_SHARD):
            length = 300 if index % self.short_every == 0 else GENERAL_HELD_OUT_MIN_CHARS + 500
            documents.append(_doc(source.repo, shard, index, length))
        return documents

    def documents(self, source: CorpusSource, shard: int, start: float):
        self.reads.append((source.repo, shard))
        documents = self.shard_documents(source, shard)
        first = int(start * len(documents))
        # Planted documents come first whatever the start, so a test knows the draw meets them.
        yield from self.extra.get((source.repo, shard), []) + documents[first:] + documents[:first]


def _draw(ds=DS, reader=None, **kwargs):
    return build_general_draw(
        ds, SECRET, reader or FakeReader(), n_train=N_TRAIN, n_test=N_TEST, n_calibration=N_CAL, sources=SOURCES, **kwargs
    )


def test_ds_label_round_trips_and_is_recognised():
    label = DS.label()
    assert label == "general-quant:fineweb-edu:c4:tourn_abc:R2:0"
    assert is_general_quant_ds(label)
    assert parse_general_quant_ds(label) == DS
    assert DS.next_attempt().label().endswith(":1")
    assert not is_general_quant_ds("continuous-quant:0:tourn_abc:label")
    assert not is_general_quant_ds(None)
    with pytest.raises(ValueError):
        parse_general_quant_ds("general-quant:fineweb-edu:c4")


def test_draw_is_deterministic_for_one_secret_and_differs_across_attempts_and_secrets():
    first, again = _draw(), _draw()
    assert first == again
    other_attempt = _draw(DS.next_attempt())
    assert {doc.hash for doc in first.test_primary} != {doc.hash for doc in other_attempt.test_primary}
    other_secret = build_general_draw(
        DS, b"another", FakeReader(), n_train=N_TRAIN, n_test=N_TEST, n_calibration=N_CAL, sources=SOURCES
    )
    assert first.document_hashes() != other_secret.document_hashes()


def test_sizes_and_the_half_and_half_mix():
    draw = _draw()
    assert len(draw.train) == N_TRAIN
    assert len(draw.test_primary) == len(draw.test_secondary) == held_out_docs_needed(N_TEST // 2)
    assert len(draw.calibration_primary) == len(draw.calibration_secondary) == held_out_docs_needed(N_CAL // 2)
    assert all(doc.text.startswith("edu") for doc in draw.train + draw.test_primary + draw.calibration_primary)
    assert all(doc.text.startswith("c4") for doc in draw.test_secondary + draw.calibration_secondary)
    assert all(len(doc.text) == GENERAL_TRAIN_CHUNK_CHARS for doc in draw.train)
    assert all(len(doc.text) == GENERAL_HELD_OUT_MIN_CHARS for doc in draw.test_primary + draw.test_secondary)


def test_splits_share_no_document_and_read_different_shards():
    reader = FakeReader()
    draw = _draw(reader=reader)
    hashes = draw.document_hashes()
    assert len(hashes) == len(set(hashes))
    assert len({shard for repo, shard in reader.reads if repo == "edu"}) == 3
    assert len({shard for repo, shard in reader.reads if repo == "c4"}) == 2


def test_shard_order_is_a_keyed_permutation():
    order = shard_order(SECRET, DS.draw_key, GeneralCorpus.FINEWEB_EDU, 14)
    assert sorted(order) == list(range(14))
    assert order != shard_order(SECRET, DS.next_attempt().draw_key, GeneralCorpus.FINEWEB_EDU, 14)


def test_corpora_of_a_slot_are_stable_and_come_from_the_right_lists():
    primary, secondary = pick_corpora("tourn_abc", "R2")
    assert (primary, secondary) == pick_corpora("tourn_abc", "R2")
    assert primary in (GeneralCorpus.FINEWEB_EDU, GeneralCorpus.FINEWEB)
    assert secondary in (GeneralCorpus.C4, GeneralCorpus.WIKIPEDIA)
    picked = {pick_corpora(f"tourn_{i}", "R2") for i in range(40)}
    assert len(picked) == 4


def test_documents_of_earlier_draws_are_never_drawn_again():
    first = _draw()
    second = _draw(used_hashes=first.document_hashes())
    assert set(first.document_hashes()).isdisjoint(second.document_hashes())


def _planted_reader(planted: str, repo: str) -> FakeReader:
    extra = {(repo, shard): [planted] for shard in range(4)}
    return FakeReader(extra=extra)


def test_an_exact_duplicate_across_splits_is_drawn_once():
    planted = _doc("planted", 0, 0)
    draw = _draw(reader=_planted_reader(planted, "edu"))
    hashes = draw.document_hashes()
    assert len(hashes) == len(set(hashes))


def test_a_train_document_sharing_a_passage_with_a_held_out_document_is_dropped():
    clean = _draw()
    held_out = clean.test_primary[0].text
    passage = " ".join(held_out.split()[:40])
    near_duplicate = passage + " " + _doc("near", 0, 0)
    reader = FakeReader(extra={("edu", shard): [near_duplicate] for shard in range(4)})
    draw = _draw(reader=reader)
    held_out_keys = set()
    for doc in draw.test_primary + draw.test_secondary + draw.calibration_primary + draw.calibration_secondary:
        held_out_keys |= ngram_keys(doc.text)
    assert all(ngram_keys(doc.text).isdisjoint(held_out_keys) for doc in draw.train)


def test_a_document_overlapping_a_public_benchmark_is_dropped_from_every_split():
    benchmark = " ".join(f"bench{i}" for i in range(400))
    planted = " ".join(f"bench{i}" for i in range(100, 160)) + " " + _doc("leak", 0, 0)
    for repo in ("edu", "c4"):
        draw = _draw(reader=_planted_reader(planted, repo), benchmark_texts=[benchmark])
        groups = draw.train + draw.test_primary + draw.test_secondary + draw.calibration_primary + draw.calibration_secondary
        assert not any("bench120" in doc.text for doc in groups)
    unfiltered = _draw(reader=_planted_reader(planted, "c4"))
    assert any("bench120" in doc.text for doc in unfiltered.test_secondary)


def test_a_shard_without_enough_long_documents_fails_the_draw():
    with pytest.raises(GeneralCorpusError, match="usable documents"):
        _draw(reader=FakeReader(short_every=1))


def test_missing_key_and_equal_corpora_are_refused():
    with pytest.raises(GeneralCorpusError, match="draw key"):
        build_general_draw(DS, b"", FakeReader(), sources=SOURCES)
    same = DS.model_copy(update={"secondary": GeneralCorpus.FINEWEB_EDU})
    with pytest.raises(GeneralCorpusError, match="both"):
        build_general_draw(same, SECRET, FakeReader(), sources=SOURCES)


def test_ngram_keys_ignore_case_and_punctuation():
    words = [f"w{i}" for i in range(20)]
    random.Random(0).shuffle(words)
    assert ngram_keys(" ".join(words)) == ngram_keys(", ".join(word.upper() for word in words))
    assert ngram_keys("too short") == set()


def test_each_draw_gets_a_fresh_random_key():
    from validator.tasks.general_corpus import new_draw_key

    keys = {new_draw_key() for _ in range(20)}
    assert len(keys) == 20 and all(len(key) == 32 for key in keys)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello world, again.", {"instruction": "Hello", "output": " world, again."}),
        ("  Lead\n\nbody text", {"instruction": "  Lead", "output": "\n\nbody text"}),
        ("single", None),
        ("trailing   ", None),
        ("   ", None),
    ],
)
def test_general_train_row_splits_off_the_first_word_and_keeps_the_text_whole(text, expected):
    row = general_train_row(text)
    assert row == expected
    if row is not None:
        assert row["instruction"] + row["output"] == text
