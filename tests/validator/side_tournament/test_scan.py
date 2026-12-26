import numpy as np

from validator.side_tournament import scan


Q1 = "A train leaves the station at noon travelling east at sixty miles per hour while a second train leaves an hour later"
Q2 = "Find the number of ordered pairs of positive integers a and b such that a squared plus b squared equals two thousand"
FILLER = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et dolore magna"


def make_index():
    return scan.PoolIndex.build(
        [(Q1, "42"), (Q2, "the answer is the sum of all the divisors of the number two thousand and seven")]
    )


def filler(n: int, tag: str = "x") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def test_normalise_matches_content_service():
    assert scan.normalise("  á\n\t b  ") == "á b"


def test_verbatim_question_in_other_completion_dropped():
    idx = make_index()
    rows = [{"id": "a", "completion": f"{FILLER} {Q1} then more"}, {"id": "b", "completion": FILLER}]
    rep = scan.scan_ngram(rows, idx, "hk")
    assert rep.dropped_ngram_ids == ["a"] and rep.rows_scanned == 2
    assert rep.dropped_scan == 1


def test_whitespace_and_case_variation_still_dropped():
    idx = make_index()
    text = Q1.upper().replace(" ", "\n  ")
    assert scan.row_ngram_hit(text, idx)


def test_long_answer_dropped():
    idx = make_index()
    assert scan.row_ngram_hit("so " + idx_answer_text() + " done", idx)


def idx_answer_text():
    return "the answer is the sum of all the divisors of the number two thousand and seven"


def test_short_number_alone_not_dropped():
    idx = make_index()
    assert not scan.row_ngram_hit("The result is 42 and that is that, so 42 it is.", idx)


def test_short_answer_with_question_fragment_dropped():
    idx = make_index()
    text = "somebody asked: a train leaves the station at noon travelling east. well, 42 is it"
    assert scan.row_ngram_hit(text, idx)


def test_short_answer_far_from_fragment_not_dropped():
    idx = make_index()
    text = "a train leaves the station at noon " + filler(200) + " 42"
    assert not scan.row_ngram_hit(text, idx)


def test_straddling_chunk_boundary_caught():
    idx = make_index()
    q = Q1.split()
    # place the 13-gram so it crosses the first chunk's end
    pre = scan.CHUNK_WORDS - 6
    text = filler(pre) + " " + " ".join(q) + " " + filler(100, "y")
    spans = scan.chunk_spans(len(text.split()))
    assert len(spans) > 1
    assert scan.row_ngram_hit(text, idx)


def test_every_ngram_inside_some_chunk():
    n = 2000
    spans = scan.chunk_spans(n)
    for i in range(n - scan.NGRAM + 1):
        assert any(a <= i and i + scan.NGRAM <= b for a, b in spans)


def test_clean_row_kept_and_streaming_filter():
    idx = make_index()
    rows = [{"id": "a", "completion": Q2}, {"id": "b", "completion": FILLER}]
    rep = scan.scan_ngram(iter(scan.keyed_rows(rows)), idx)
    assert [r["id"] for r in scan.keep_rows(rows, rep)] == ["b"]


def test_several_rows_per_id_dropped_one_by_one():
    idx = make_index()
    rows = [{"id": "q", "completion": FILLER}, {"id": "q", "completion": f"{FILLER} {Q1}"}, {"id": "r", "completion": FILLER}]
    keyed = scan.keyed_rows(rows)
    assert [r["id"] for r in keyed] == ["0", "1", "2"]
    rep = scan.scan_ngram(keyed, idx)
    assert rep.dropped_ngram_ids == ["1"]
    assert list(scan.keep_rows(rows, rep)) == [rows[0], rows[2]]


def test_short_question_exact_match():
    idx = scan.PoolIndex.build([("What is seven plus nine today?", "16")])
    assert scan.row_ngram_hit("blah what is seven plus nine today? blah", idx)
    assert not scan.row_ngram_hit("what is seven times nine today", idx)


class FakeEmbedder:
    """Maps a text to a bag-of-concepts vector: synonyms share a dimension."""

    CONCEPTS = [("train", "locomotive"), ("noon", "midday"), ("east", "eastward"), ("integers", "whole"), ("cooking", "recipe")]

    def embed(self, texts):
        out = np.zeros((len(texts), len(self.CONCEPTS)), dtype=np.float32)
        for i, t in enumerate(texts):
            for j, syns in enumerate(self.CONCEPTS):
                out[i, j] = sum(w in t.lower() for w in syns)
        return out + 1e-3


def test_fake_embedder_paraphrase_flagged():
    emb = FakeEmbedder()
    q_emb = emb.embed(["a train leaves at noon going east"])
    rows = [
        {"id": "p", "completion": "a locomotive departs at midday heading eastward"},
        {"id": "c", "completion": "a nice cooking recipe for dinner"},
    ]
    assert scan.embed_scan(rows, emb, q_emb, threshold=0.8, batch_size=1) == ["p"]
    rep = scan.apply_embed_flags(scan.scan_ngram(rows, make_index(), "hk"), ["p", "p"])
    assert rep.dropped_embed == 1 and rep.dropped_scan == 1
    s = rep.summary()
    assert s["rows_scanned"] == 2 and s["examples_embed"] == ["p"]


def test_embed_dedups_ids_dropped_by_ngram():
    rows = [{"id": "a", "completion": Q1}]
    rep = scan.apply_embed_flags(scan.scan_ngram(rows, make_index()), ["a"])
    assert rep.dropped_ngram == 1 and rep.dropped_embed == 0 and rep.dropped_scan == 1


def test_evaluate_threshold_metrics():
    emb = FakeEmbedder()
    pairs = [
        ("a train leaves at noon going east", "a locomotive departs at midday heading eastward"),
        ("count integers", "how many whole numbers"),
        ("count integers again", "something about cooking"),  # a missed paraphrase
    ]
    clean = ["a cooking recipe", "another recipe", "cooking tips", "recipe book"]
    lo, hi = scan.evaluate_threshold(emb, pairs, clean, thresholds=(0.5, 0.99))
    assert lo.recall == 2 / 3 and lo.false_drop_rate == 0
    assert hi.recall <= lo.recall
    assert scan.pick_threshold([lo, hi]) == lo
    assert scan.pick_threshold([scan.ThresholdMetrics(0.5, 1, 0.5, 1, 1)]) is None
