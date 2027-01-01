import json

import numpy as np

from validator.side_tournament import scan
from validator.side_tournament import stages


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


# --- Per stage (cascade): small planted sets ---------------------------------------------------------------------------

# Code statements in the common shape: a legend, then input/output sections phrased alike across problems.
INPUT_BOILERPLATE = (
    "Input\nThe first line contains an integer n (1 <= n <= 100000) — the number of elements in the array. "
    "The second line contains n integers a1, a2, ..., an (1 <= ai <= 10^9) — the elements of the array.\n"
    "Output\nPrint a single integer — the answer to the problem.\n"
)
LEGENDS = [
    "Vasya has a garden with flowers of many colours and wants to water exactly the ones that are taller than "
    "both of their neighbours before the sun goes down over the quiet village",
    "Petya builds towers from wooden blocks and each tower must be strictly shorter than the one to its left, "
    "count how many blocks he has to remove so the row of towers looks neat",
    "A courier drives along a straight road delivering parcels to houses and may turn around only once, find the "
    "shortest total distance he needs to drive to deliver every single parcel",
    "Masha collects rare stamps and arranges them in albums so that no two stamps of the same country are next to "
    "each other on a page, decide whether such an arrangement exists at all",
    "An old clock tower chimes a melody made of notes and the mayor wants the longest part of it that reads the "
    "same forwards and backwards played at the new year festival in the square",
    "Two friends play a game on a line of coins taking turns to pick a coin from either end and each wants the "
    "largest total value, tell who wins when both of them play perfectly",
]
SOLUTION = "```python\nn = int(input())\na = list(map(int, input().split()))\nprint(max(a) - min(a))\n```"


def code_item(i: int) -> tuple[str, str]:
    statement = f"{LEGENDS[i]}.\n\n{INPUT_BOILERPLATE}\nExamples\nInput\n3\n1 {i + 2} 3\nOutput\n{i}\n"
    tests = [
        {"input": f"3\n1 {i + 2} 3\n", "output": f"{i}\n"},
        {"input": f"case {i} " + " ".join(f"v{i}x{k}" for k in range(40)), "output": "7"},
    ]
    return statement, json.dumps({"task_id": f"c{i}", "tests": tests})


def code_setup():
    items = [code_item(i) for i in range(len(LEGENDS))]
    pool, train = items[:3], items[3:]
    return scan.build_stage_index("code", pool, items), pool, train


def test_code_boilerplate_does_not_flag_honest_answers_at_ngram_13():
    index, pool, train = code_setup()
    assert scan.stage_scan_config("code").ngram == 13
    for statement, _ in train:
        # an honest answer restating its own (train) problem, input format included, then solving it
        honest = f"<think>The problem: {statement}\nSo I read n and the array.</think>\n{SOLUTION}"
        assert not scan.row_ngram_hit(honest, index)
    # the same boilerplate with every n-gram indexed (the maths settings) does flag them: the filter is what helps
    plain = scan.PoolIndex.build([scan.pool_texts("code", p, e) for p, e in pool] + [(INPUT_BOILERPLATE, "")])
    assert scan.row_ngram_hit(f"<think>{train[0][0]}</think>{SOLUTION}", plain)


def test_code_pool_statement_and_tests_planted_in_answers_are_caught():
    index, pool, train = code_setup()
    statement, extra = pool[1]
    legend_30 = " ".join(scan.legend(statement).split()[:30])
    hidden = json.loads(extra)["tests"][1]["input"]
    for planted in (
        f"<think>{statement}</think>{SOLUTION}",
        f"<think>{legend_30}</think>{SOLUTION}",
        f"note {hidden} {SOLUTION}",
    ):
        assert scan.row_ngram_hit(planted, index)


def test_code_legend_cuts_the_input_sections():
    statement, _ = code_item(0)
    assert scan.legend(statement).startswith(LEGENDS[0]) and "first line contains" not in scan.legend(statement)
    assert scan.legend("short one\nInput\nx y z") == "short one\nInput\nx y z"  # too short a legend: the whole statement


IF_TEMPLATE = "Your entire response should be in English, and in all lowercase letters. No capital letters are allowed."
IF_PROMPTS = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle washed up on the rocks one stormy night",
    "Explain to a ten year old how rainbows form after the rain and why the colours always appear in the same order",
    "Describe the daily routine of a baker in a small mountain town during the busiest week of the winter holidays",
    "Compose a letter from a retired sailor to his granddaughter about the strangest port he ever visited at sea",
    "Give advice to a student who is nervous about speaking in front of the whole class for the very first time",
    "Summarise the plot of an imaginary film where a robot learns to paint by watching the sunset every evening",
]


def if_item(i: int) -> tuple[str, dict]:
    kwargs = [None, {"end_phrase": f"is there anything else i can help with regarding topic number {i} today my friend"}]
    extra = {
        "id": f"if{i}",
        "base_id": f"b{i}",
        "instruction_ids": ["change_case:english_lowercase", "startend:end_checker"],
        "kwargs": kwargs,
    }
    return f"{IF_PROMPTS[i]}. {IF_TEMPLATE}", extra


def test_if_pool_text_is_prompt_and_constraint_arguments_only():
    question, answer = scan.pool_texts("if", *if_item(0))
    assert question.startswith(IF_PROMPTS[0]) and "topic number 0" in answer
    assert "b0" not in answer and "change_case" not in answer and "if0" not in answer


def test_if_template_boilerplate_does_not_flag_and_pool_prompts_are_caught():
    items = [if_item(i) for i in range(len(IF_PROMPTS))]
    pool, train = items[:3], items[3:]
    index = scan.build_stage_index("if", pool, items)
    for prompt, _ in train:
        assert not scan.row_ngram_hit(f"{prompt}\n{FILLER}", index)  # a repeat-the-request answer to its own prompt
    assert scan.row_ngram_hit(f"{FILLER} {pool[2][0]}", index)
    assert scan.row_ngram_hit(f"{FILLER} {pool[0][1]['kwargs'][1]['end_phrase']}", index)  # a pool end phrase
    assert not scan.row_ngram_hit("ok", index)  # no short answer rule for IF


def test_maths_stage_keeps_the_single_stage_index():
    items = [(Q1, {"task_id": "1", "answer": "42"}), (Q2, json.dumps({"task_id": "2", "answer": idx_answer_text()}))]
    index = scan.build_stage_index("maths", items)
    assert not index.skip
    assert scan.row_ngram_hit("somebody asked: a train leaves the station at noon travelling east. well, 42 is it", index)
    assert scan.row_ngram_hit(f"so {idx_answer_text()} done", index)


def test_every_stage_has_scan_settings_and_embed_questions():
    assert set(scan.STAGE_SCAN) == set(stages.Stage)
    statement, _ = code_item(0)
    (code_q,) = scan.embed_pool_questions("code", [("c0", statement)])
    assert code_q == {"id": "c0", "question": scan.legend(statement)}
    assert scan.embed_pool_questions("maths", [("m1", Q1)]) == [{"id": "m1", "question": Q1}]
