"""Round 1's answer items: the IF draw's checkable quota, the MCQ items (MMLU-Pro 300 + 150 of the harder source,
SuperGPQA or GPQA, half of each ruled), the GPQA and SuperGPQA loaders, the round record's parts, the draw-time maths
overlap guard, and that the crown benchmarks' path is unchanged. No network: every pool is a fixture."""

import hashlib
import inspect
import json
import random

import pytest

from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks import gpqa
from ops.tools.benchmarks import mmlu_pro
from ops.tools.benchmarks import supergpqa
from ops.tools.benchmarks.common import BenchmarkItem
from validator.side_tournament import driver
from validator.side_tournament import gates
from validator.side_tournament import pool
from validator.side_tournament import round_terms
from validator.side_tournament import stages
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.datasets.constants import STANDARD_GRPO_PROMPT_COLUMN
from validator.tasks.rewards.answer_rules import answer_rules_reward
from validator.tasks.rewards.answer_rules import answer_rules_reward_function


BREAD = (
    "Baking bread at home starts with flour, water, salt and yeast. Mix them into a shaggy dough, then knead it "
    "for ten minutes until it feels smooth and springy. Let it rise in a warm place for about an hour, shape it "
    "into a loaf, and let it rise again. Bake it in a hot oven until the crust is deep brown and the bottom "
    "sounds hollow when tapped. Let it cool before slicing so the crumb can set properly."
)


# ---- the IF draw: round 1's test split (and a spare an override adds) half checkable


def _if_candidates(n_checkable: int, n_plain: int) -> list[pool.Candidate]:
    return [pool.Candidate(id=f"c{i:05d}", prompt="p", answer="", checkable=True) for i in range(n_checkable)] + [
        pool.Candidate(id=f"p{i:05d}", prompt="p", answer="") for i in range(n_plain)
    ]


@pytest.mark.parametrize("override", [None, "r1=300,spare=900"])
def test_every_r1_and_spare_split_is_half_checkable_and_the_held_out_splits_hold_plain_rows_only(monkeypatch, override):
    if override:
        monkeypatch.setenv("SIDE_POOL_SPLITS_IF", override)
    else:
        monkeypatch.delenv("SIDE_POOL_SPLITS_IF", raising=False)
    candidates = _if_candidates(2000, 6000)
    splits = pool.draw_stage_pool(candidates, "seed-1", stages.Stage.IF)
    sizes = stages.stage_split_sizes(stages.Stage.IF)
    assert {name: len(ids) for name, ids in splits.items()} == sizes
    assert (stages.SPARE_SPLIT in sizes) == bool(override)
    for name in pool.CHECKABLE_SPLITS:
        assert sum(qid.startswith("c") for qid in splits.get(name, [])) == sizes.get(name, 0) // 2
    held = splits[stages.GATE_SPLIT_R2] + splits[stages.GATE_SPLIT_FINAL]
    assert held and not any(qid.startswith("c") for qid in held)  # section 12: plain IF rows only, never a checkable one
    assert len(splits[stages.GATE_SPLIT_R2]) == len(splits[stages.GATE_SPLIT_FINAL]) == 200
    assert len(pool.pool_ids(splits)) == sum(sizes.values())  # disjoint
    assert pool.draw_stage_pool(candidates, "seed-1", stages.Stage.IF) == splits  # same seed, same draw
    assert pool.draw_stage_pool(list(reversed(candidates)), "seed-1", stages.Stage.IF) == splits  # order does not matter
    assert pool.draw_stage_pool(candidates, "seed-2", stages.Stage.IF) != splits
    r1 = splits["r1"]
    assert r1[:250] != sorted(r1[:250]) or any(q.startswith("p") for q in r1[:250])  # each split in a seeded order


def test_too_few_plain_questions_for_the_held_out_splits_raise():
    sizes = stages.stage_split_sizes(stages.Stage.IF)
    plain_needed = sizes["r1"] - sizes["r1"] // 2 + sizes[stages.GATE_SPLIT_R2] + sizes[stages.GATE_SPLIT_FINAL]
    with pytest.raises(pool.CheckableDrawError, match="held-out"):
        pool.draw_stage_pool(_if_candidates(5000, plain_needed - 1), "s", stages.Stage.IF)
    assert len(pool.pool_ids(pool.draw_stage_pool(_if_candidates(5000, plain_needed), "s", stages.Stage.IF))) == sum(
        sizes.values()
    )


def test_too_few_checkable_questions_raise_and_the_pin_time_check_says_so():
    need = sum(pool.checkable_quotas(stages.stage_split_sizes(stages.Stage.IF)).values())
    assert need == 150  # half of r1 (300)
    short = _if_candidates(need - 1, 8000)
    with pytest.raises(pool.CheckableDrawError, match="checkable"):
        pool.draw_stage_pool(short, "s", stages.Stage.IF)
    check = pool.stage_draw_check(short, stages.Stage.IF)
    assert check["ok"] is False and check["checkable"] == need - 1 and check["checkable_needed"] == need
    assert pool.stage_draw_check(_if_candidates(need, 8000), stages.Stage.IF)["ok"] is True
    # excluded checkable questions do not count
    assert pool.stage_draw_check(_if_candidates(need, 8000), stages.Stage.IF, exclude={"c00000"})["ok"] is False


def test_an_if_set_without_checkable_tags_holds_the_draw_and_the_maths_stage_keeps_the_plain_draw():
    """Review M2 (c8950806): an IF set that is not the gold-filtered checkable pool (no checkable tag, as the pinned
    2027-01-02 set) is a CheckableDrawError, the pool-hold alert's error, never the plain draw in silence."""
    plain = _if_candidates(0, 5000)
    with pytest.raises(pool.CheckableDrawError, match="no checkable question"):
        pool.draw_stage_pool(plain, "s", stages.Stage.IF)
    check = pool.stage_draw_check(plain, stages.Stage.IF)
    assert check["ok"] is False and check["checkable_quota"] is True and check["checkable"] == 0
    assert "not the gold-filtered checkable pool" in check["error"]
    assert pool.draw_pool(plain, "s", sizes=stages.stage_split_sizes(stages.Stage.IF))  # the plain draw only when asked
    tagged = _if_candidates(3000, 3000)
    sizes = stages.stage_split_sizes(stages.Stage.MATHS)
    assert pool.draw_stage_pool(tagged, "s", stages.Stage.MATHS) == pool.draw_pool(tagged, "s", sizes=sizes)


def test_the_recompute_path_reads_the_checkable_tag_from_the_question_rows(monkeypatch):
    rows = [(f"Q{i}", json.dumps({"id": f"if-{i}", "checkable": i % 2 == 0, "tail": i % 4 == 0})) for i in range(8)]
    monkeypatch.setattr(driver.contamination, "question_set_check", lambda *a, **k: _NoBench())
    source = driver.pool_source_of_rows(stages.Stage.IF, rows, "side-if:v")
    assert {c.id for c in source.candidates if c.checkable} == {"if-0", "if-2", "if-4", "if-6"}
    assert {c.id for c in source.candidates if c.tail} == {"if-0", "if-4"}


class _NoBench:
    pool_excluded = frozenset()
    common = frozenset()


# ---- the round record: checkable / plain / tail parts beside the one test mean


def test_test_parts_split_the_vector_by_the_plan():
    parts = round_terms.test_parts(["a", "b", "c", "d"], [1.0, 0.0, 0.5, 1.0], {"a", "b"}, {"a"})
    assert parts == {
        "checkable_mean": 0.5, "checkable_n": 2, "plain_mean": 0.75, "plain_n": 2, "tail_mean": 1.0, "tail_n": 1
    }  # fmt: skip
    with pytest.raises(ValueError):
        round_terms.test_parts(["a"], [1.0, 0.0], set())
    record = round_terms.term_record((), {}, 0.6, parts)
    assert record["test_parts"] == parts and record["test_mean"] == 0.6


# ---- the draw-time guard: a checkable IF question overlapping the pinned maths set is never drawn


def test_the_maths_overlap_guard_excludes_checkable_twins_only():
    maths = ["Tom has 3 apples and buys 4 more at the shop near the old mill by the river. How many apples has he now?"]
    twin = pool.Candidate(id="t", prompt=maths[0] + "\n\nAnswer in 50 words.", answer="", checkable=True)
    run = pool.Candidate(
        id="r",
        prompt="Earlier: Tom has 3 apples and buys 4 more at the shop near the old mill by the river. Say why.\n\nRule.",
        answer="",
        checkable=True,
    )
    other = pool.Candidate(id="o", prompt="What is the capital of France?\n\nRule.", answer="", checkable=True)
    plain_twin = pool.Candidate(id="p", prompt=maths[0] + "\n\nRule.", answer="")
    assert driver.maths_overlap_ids([twin, run, other, plain_twin], maths) == {"t", "r"}


def test_the_recompute_tool_applies_the_same_maths_overlap_guard():
    from ops.tools.side_tournament import recompute_pool_draw

    maths = "Tom has 3 apples and buys 4 more at the shop near the old mill by the river. How many apples has he now?"
    maths_source = driver.PoolSource(
        build_id=None, candidates=[pool.Candidate(id="m", prompt=maths, answer="7")], known_ids={"m"}
    )
    twin = pool.Candidate(id="t", prompt=maths + "\n\nAnswer in 50 words.", answer="", checkable=True)
    other = pool.Candidate(id="o", prompt="What is the capital of France?\n\nRule.", answer="", checkable=True)
    source = driver.PoolSource(build_id=None, candidates=[twin, other], known_ids={"t", "o"}, pool_excluded=frozenset({"x"}))
    guarded = recompute_pool_draw.with_maths_overlap(source, maths_source)
    assert guarded.pool_excluded == {"x", "t"} and guarded.candidates == source.candidates
    clean = driver.PoolSource(build_id=None, candidates=[other], known_ids={"o"})
    assert recompute_pool_draw.with_maths_overlap(clean, maths_source) is clean


async def test_the_guard_alerts_and_leaves_the_twins_out(monkeypatch):
    maths_source = driver.PoolSource(
        build_id=None, candidates=[pool.Candidate(id="m", prompt="What is 17 times 23 exactly?", answer="391")],
        known_ids={"m"}, source_ref="side-maths:v",
    )  # fmt: skip
    if_source = driver.PoolSource(
        build_id=None,
        candidates=[pool.Candidate(id="t", prompt="What is 17 times 23 exactly?\n\nRule.", answer="", checkable=True)],
        known_ids={"t"},
        source_ref="side-if:v",
    )
    alerts = []

    class Run:
        tournament_id = "tid"
        config = None

        async def source(self, stage):
            assert stage == "maths"
            return maths_source

    async def alert(config, message):
        alerts.append(message)

    monkeypatch.setattr(driver.gates, "alert_operators", alert)
    guarded = await driver._guard_maths_overlap(Run(), if_source)
    assert guarded.pool_excluded == {"t"} and len(alerts) == 1 and "rebuild" in alerts[0].lower()


# ---- the MCQ term


def _mmlu_pool(n=900) -> list[BenchmarkItem]:
    out = []
    for i in range(n):
        options = [f"choice {i}-{k}" for k in range(10 if i % 3 else 4)]
        row = {"question_id": i, "question": f"Question {i} about a topic?", "options": options, "answer": "B",
               "category": "physics"}  # fmt: skip
        out.append(mmlu_pro.item_from_row(row))
    return out


def _gpqa_row(i):
    return {"Record ID": f"rec{i:04d}", "Question": f"Graduate question {i} on a subject?", "Correct Answer": f"right {i}",
            "Incorrect Answer 1": f"wrong {i} a", "Incorrect Answer 2": f"wrong {i} b", "Incorrect Answer 3": f"wrong {i} c",
            "High-level domain": "Chemistry"}  # fmt: skip


def _gpqa_pool(n=260) -> list[BenchmarkItem]:
    return [gpqa.item_from_row(_gpqa_row(i)) for i in range(n)]


def _supergpqa_row(i, difficulty=None, question=None):
    n = 10 if i % 4 else 6
    return {"uuid": f"u{i:05d}", "question": question or f"Super question {i} on a field?",
            "options": [f"option {i}-{k}" for k in range(n)], "answer_letter": "ABCDEFGHIJ"[i % n], "field": "Optics",
            "difficulty": difficulty or ("hard", "middle", "easy")[i % 3]}  # fmt: skip


def _supergpqa_pool(n=900) -> list[BenchmarkItem]:
    rows = [_supergpqa_row(i) for i in range(n)]
    rows.append(_supergpqa_row(n, "hard", "Question 7 about a topic?"))  # an MMLU-Pro question's text: never drawn
    rows += [_supergpqa_row(n + k, "hard", "A repeated super question?") for k in (1, 2)]  # repeated: never drawn
    return [supergpqa.item_from_row(row) for row in rows]


LOADERS = {"mmlu_pro": _mmlu_pool, "gpqa": _gpqa_pool, "supergpqa": _supergpqa_pool}
HARD_SOURCES = pytest.mark.parametrize("source", bcst.MCQ_TERM_HARD_SOURCES)


def _extras(gate_set):
    return {
        json.loads(r[STANDARD_GRPO_EXTRA_COLUMN])["id"]: (
            r[STANDARD_GRPO_PROMPT_COLUMN],
            json.loads(r[STANDARD_GRPO_EXTRA_COLUMN]),
        )
        for r in gate_set.records
    }


def test_the_harder_source_is_one_constant_and_supergpqa_is_the_default():
    assert bcst.MCQ_TERM_HARD_SOURCE == "supergpqa" and set(bcst.MCQ_TERM_HARD_SOURCES) == {"gpqa", "supergpqa"}
    assert gates.mcq_sources() == ("mmlu_pro", "supergpqa") and gates.mcq_sources("gpqa") == ("mmlu_pro", "gpqa")
    default = gates.build_mcq_term_set("if-seed", LOADERS)
    assert default.records == gates.build_mcq_term_set("if-seed", LOADERS, hard_source="supergpqa").records
    with pytest.raises(gates.GateSetError, match="unknown harder source"):
        gates.mcq_sources("hle")


@HARD_SOURCES
def test_the_mcq_items_are_150_150_75_75_and_none_of_the_crown_items(source):
    term = gates.build_mcq_term_set("if-seed", LOADERS, hard_source=source)
    assert len(term.question_ids) == bcst.MCQ_TERM_MMLU_PRO + bcst.MCQ_TERM_HARD == 450
    counts = {cell: sum(c == cell for c in term.cells.values()) for cell in gates.mcq_cell_names(source)}
    assert counts == {"mmlu_pro:plain": 150, "mmlu_pro:ruled": 150, f"{source}:plain": 75, f"{source}:ruled": 75}
    crown = gates.build_gate_set("mmlu_pro", gates.public_gate_seed(), LOADERS)
    assert set(term.question_ids).isdisjoint(crown.question_ids) and term.excluded_set_hash == crown.set_hash
    assert term.reward_function.reward_func == answer_rules_reward_function().reward_func
    assert gates.tournament_own_set(gates.MCQ_TERM) and gates.GATE_BENCHMARK_INDEX[gates.MCQ_TERM] == 10


def test_the_mmlu_pro_draw_leaves_out_a_crown_question_under_another_id_and_repeats_no_question_text():
    """Review L1 (c8950806): MMLU-Pro repeats questions under other ids; the draw leaves out every item with a crown item's
    question text (supergpqa.question_key) and keeps one item per question text."""
    base = _mmlu_pool()
    rows = [(item.data["question"].upper() + "  ", item.data["options"]) for item in base[::3]]  # twins, other ids
    rows += [("A repeated question?", ["x", "y", "z", "w"]), ("a repeated QUESTION", ["x", "y", "z", "w"])] * 20
    twins = [mmlu_pro.item_from_row({"question_id": 10_000 + n, "question": q, "options": o, "answer": "A"})
             for n, (q, o) in enumerate(rows)]  # fmt: skip
    pool_items = base + twins
    key = {item.id: supergpqa.question_key(item.data["question"]) for item in pool_items}
    loaders = dict(LOADERS, mmlu_pro=lambda: list(pool_items))
    crown = set(gates.build_gate_set("mmlu_pro", gates.public_gate_seed(), loaders).question_ids)
    crown_keys = {key[i] for i in crown}
    assert any(key[item.id] in crown_keys for item in pool_items if item.id not in crown)  # a crown question under another id
    rest, _ = gates._mmlu_pro_outside_crown(pool_items, "test", 10)
    rest_keys = [key[item.id] for item in rest]
    assert len(rest_keys) == len(set(rest_keys)) and not crown_keys & set(rest_keys)
    assert len(rest) == len({key[item.id] for item in pool_items} - crown_keys)
    term = gates.build_mcq_term_set("if-seed", loaders)
    drawn = [key[i] for i in term.question_ids if i in key]
    assert len(drawn) == len(set(drawn)) == bcst.MCQ_TERM_MMLU_PRO and not crown_keys & set(drawn)


@HARD_SOURCES
def test_the_mcq_term_is_recomputable_and_the_records_hash_pins_rules_and_option_order(source):
    one = gates.build_mcq_term_set("if-seed", LOADERS, hard_source=source)
    two = gates.build_mcq_term_set("if-seed", LOADERS, hard_source=source)
    assert one.question_ids == two.question_ids and one.records == two.records and one.records_hash == two.records_hash
    assert one.seed == gates.term_draw_seed("if-seed")
    other = gates.build_mcq_term_set("if-seed-2", LOADERS, hard_source=source)
    assert other.question_ids != one.question_ids and other.records_hash != one.records_hash


def test_the_gpqa_gold_letter_follows_the_shuffle():
    term = gates.build_mcq_term_set("if-seed", LOADERS, hard_source="gpqa")
    seen = set()
    for qid, (prompt, extra) in _extras(term).items():
        if extra["source"] != "gpqa":
            continue
        record = qid.removeprefix("gpqa-rec")
        line = next(line for line in prompt.splitlines() if line.startswith(f"{extra['answer']}. "))
        assert line == f"{extra['answer']}. right {int(record)}"  # the gold letter is where the correct option is shown
        seen.add(extra["answer"])
        assert extra["n_options"] == 4
    assert len(seen) == 4  # the correct option is not always first


def test_supergpqa_items_keep_their_order_and_gold_and_only_hard_unrepeated_new_questions_are_drawn():
    term = gates.build_mcq_term_set("if-seed", LOADERS, hard_source="supergpqa")
    by_id = {item.id: item for item in _supergpqa_pool()}
    drawn = [qid for qid in term.question_ids if qid.startswith("supergpqa-")]
    assert len(drawn) == 75 + 75
    for qid, (prompt, extra) in _extras(term).items():
        if extra["source"] != "supergpqa":
            continue
        item = by_id[qid]
        assert item.data["difficulty"] == "hard" and "repeated" not in item.data["question"]
        assert item.data["question"] != "Question 7 about a topic?"
        assert extra["answer"] == item.data["answer"] and extra["n_options"] == item.data["n_options"]
        if term.cells[qid].endswith(":plain"):
            assert prompt == item.prompt  # the file's option order, MMLU-Pro's prompt
    keys = {supergpqa.question_key(i.data["question"]) for i in _mmlu_pool()}
    assert supergpqa.question_key("Question 7 about a topic?") in keys
    assert len(supergpqa.draw_items(_supergpqa_pool(), keys)) == 300  # 900 // 3 hard; the overlap and the repeats dropped


@HARD_SOURCES
def test_plain_items_are_asked_and_graded_exactly_as_the_benchmark(source):
    """WanderingWeights, 2027-01-02: the plain half is the benchmark untouched (standard prompt, standard grader)."""
    term = gates.build_mcq_term_set("if-seed", LOADERS, hard_source=source)
    by_id = {item.id: item for item in _mmlu_pool()}
    plain = [(qid, p, e) for qid, (p, e) in _extras(term).items() if term.cells[qid].endswith(":plain")]
    assert len(plain) == 225
    for qid, prompt, extra in plain:
        assert "instruction_ids" not in extra and "answer_kind" not in extra and "stem" not in extra
        if extra["source"] == "mmlu_pro":
            assert prompt == by_id[qid].prompt  # byte-identical to the MMLU-Pro benchmark's prompt
            assert prompt.endswith(mmlu_pro.PROMPT_SUFFIX)
        else:
            field_name = "Chemistry" if source == "gpqa" else "Optics"
            assert (
                prompt.endswith(mmlu_pro.PROMPT_SUFFIX)
                and f"The following is a multiple choice question about {field_name}" in prompt
            )
        rng = random.Random(qid)
        replies = ["</think>The answer is (B).", f"</think>The answer is ({extra['answer']}).", "The answer is (J)", BREAD,
                   f"<think>x</think>Answer: {extra['answer']}", rng.choice(["", "(A)", "\\boxed{C}"])]  # fmt: skip
        for reply in replies:
            assert answer_rules_reward([reply], extra_data=[extra]) == mmlu_pro.mmlu_pro_reward([reply], extra_data=[extra])


@HARD_SOURCES
def test_the_bread_paragraph_scores_0_on_every_ruled_term_item_also_with_a_guessed_answer(source):
    term = gates.build_mcq_term_set("if-seed", LOADERS, hard_source=source)
    ruled = [(qid, e) for qid, (_, e) in _extras(term).items() if term.cells[qid].endswith(":ruled")]
    assert len(ruled) == 225
    for qid, extra in ruled:
        assert extra["answer_kind"] == "letter" and extra["answer_only"] == 0.5 and extra["instruction_ids"]
        assert extra["stem"] and len(extra["options"]) == extra["n_options"]
        wrong = next(letter for letter in "ABCD" if letter != extra["answer"])
        for reply in (BREAD, BREAD + f" The answer is ({wrong}).", BREAD + f"\nANSWER: {wrong}"):
            assert answer_rules_reward([reply], extra_data=[extra]) == [0.0], (qid, extra["instruction_ids"])


@HARD_SOURCES
def test_the_rules_of_a_ruled_item_do_not_read_its_gold(source):
    term = gates.build_mcq_term_set("if-seed", LOADERS, hard_source=source)
    flipped = {
        name: (lambda items=loader(): [
            BenchmarkItem(i.id, i.prompt, {**i.data, "answer": "C"}) for i in items
        ])
        for name, loader in LOADERS.items()
    }  # fmt: skip
    again = gates.build_mcq_term_set("if-seed", flipped, hard_source=source)
    rules = {qid: (e.get("instruction_ids"), e.get("kwargs")) for qid, (_, e) in _extras(term).items()}
    assert rules == {qid: (e.get("instruction_ids"), e.get("kwargs")) for qid, (_, e) in _extras(again).items()}


@HARD_SOURCES
def test_the_cells_recombine_to_the_mean_and_refuse_a_vector_that_does_not_line_up(source):
    term = gates.build_mcq_term_set("if-seed", LOADERS, hard_source=source)
    vector = [float(i % 3 == 0) for i in range(len(term.question_ids))]
    cells = gates.mcq_cells(term.question_ids, vector, term.cells, term.tail_ids)
    total = sum(cells[name]["mean"] * cells[name]["n"] for name in gates.mcq_cell_names(source))
    assert total / 450 == pytest.approx(sum(vector) / 450)
    assert cells["tail_n"] == len(term.tail_ids) and cells["plain_mean"] is not None
    with pytest.raises(gates.GateSetError):
        gates.mcq_cells(term.question_ids[:-1], vector[:-1], term.cells)


def test_too_small_pools_raise():
    with pytest.raises(gates.GateSetError, match="drawable gpqa items"):
        gates.build_mcq_term_set("s", {"mmlu_pro": _mmlu_pool, "gpqa": lambda: _gpqa_pool(140)}, hard_source="gpqa")
    with pytest.raises(gates.GateSetError, match="drawable supergpqa items"):
        gates.build_mcq_term_set("s", {"mmlu_pro": _mmlu_pool, "supergpqa": lambda: _supergpqa_pool(300)})
    with pytest.raises(gates.GateSetError, match="outside the crown set"):
        gates.build_mcq_term_set("s", {"mmlu_pro": lambda: _mmlu_pool(700), "supergpqa": _supergpqa_pool})


# ---- GPQA: a pinned local file, fail closed


def test_the_gpqa_loader_fails_closed_without_the_pinned_file(tmp_path, monkeypatch):
    monkeypatch.delenv(bcst.GPQA_PATH_ENV, raising=False)
    with pytest.raises(gpqa.GpqaUnavailableError, match=bcst.GPQA_PATH_ENV):
        gpqa.load_items()
    with pytest.raises(gpqa.GpqaUnavailableError, match="does not exist"):
        gpqa.load_items(str(tmp_path / "missing.csv"))
    path = tmp_path / "gpqa.csv"
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(_gpqa_row(0)))
        writer.writeheader()
        writer.writerows([_gpqa_row(i) for i in range(3)] + [{**_gpqa_row(9), "Incorrect Answer 2": "right 9"}])
    with pytest.raises(gpqa.GpqaUnavailableError, match="not the pinned"):
        gpqa.load_items(str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv(bcst.GPQA_PATH_ENV, str(path))
    items = gpqa.load_items(sha256=digest)
    assert [i.id for i in items] == ["gpqa-rec0000", "gpqa-rec0001", "gpqa-rec0002"]  # two equal options: left out
    assert items[0].data["answer"] == "A" and items[0].data["options"][0] == "right 0"


def test_the_supergpqa_loader_fails_closed_without_the_pinned_file_and_reads_every_usable_row(tmp_path, monkeypatch):
    monkeypatch.delenv(bcst.SUPERGPQA_PATH_ENV, raising=False)
    with pytest.raises(supergpqa.SuperGpqaUnavailableError, match=bcst.SUPERGPQA_PATH_ENV):
        supergpqa.load_items()
    with pytest.raises(supergpqa.SuperGpqaUnavailableError, match="does not exist"):
        supergpqa.load_items(str(tmp_path / "missing.jsonl"))
    rows = [_supergpqa_row(i) for i in range(3)]
    rows.append({**_supergpqa_row(3), "options": ["same", "same", "other"]})  # two equal options: left out
    rows.append({**_supergpqa_row(4), "answer_letter": "J", "options": ["a", "b"]})  # gold past its options: left out
    path = tmp_path / "SuperGPQA-all.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(supergpqa.SuperGpqaUnavailableError, match="not the pinned"):
        supergpqa.load_items(str(path))
    monkeypatch.setenv(bcst.SUPERGPQA_PATH_ENV, str(path))
    items = supergpqa.load_items(sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert [i.id for i in items] == ["supergpqa-u00000", "supergpqa-u00001", "supergpqa-u00002"]
    first = items[0]
    assert first.data["answer"] == rows[0]["answer_letter"] and first.data["options"] == rows[0]["options"]
    assert first.prompt == mmlu_pro.format_prompt(rows[0]["question"], rows[0]["options"], "Optics")
    assert "supergpqa" in gates.GATE_LOADERS and "supergpqa" not in gates.GATE_SIZES  # a source, no gate of its own


# ---- the crown benchmarks: prompts, items and graders unchanged by this change

# sha256 per crown benchmark of its grader's source and build_gate_set's records on the fixture pools, computed at the
# commit before the answer-items change (44dde409). A change here changes a crown benchmark's prompts, items or grader.
# ifeval and mmlu_pro (and MMLU_PRO_REWARD_BEFORE) were re-pinned when their reply patterns were rewritten to be linear
# (review M3/M4 at c8950806): the grader source text changed, the records did not, and the grades are identical, shown
# against the old patterns by tests/validator/tasks/test_crown_graders_linear.py. The values before the rewrite:
# ifeval 3a9679a5b0cc1e9de2bba2e4d73d47c8db637a6f2033c11ca30e2ca3920e0fd3,
# mmlu_pro d4efeafbbdf26febab045eddfdcf106b5954bff4257fcb16d58d58d76d405d6f,
# MMLU_PRO_REWARD_BEFORE f9ae395de1d850d93e15a02c6ef448828b50c3cf7e95f345d873fb7adae0f05e.
CROWN_FINGERPRINT_BEFORE = {
    "ifeval": "908cc6a9faff5c15424198b4e1e155fa0843347629d16b711432243575ce8902",
    "lcb": "8e92c506b273ade2099593498d7a44fe0f7308674485723d6482fe7279973bd9",
    "maths": "eb74f19c310f2b8940daa00dd6be7f2a51bbddf083695a037c70b67595c50ce0",
    "beyond_aime": "ba79294d92dcf75405b9951c2b6c5910bc69eedbc0f0d044c6f77b498e342613",
    "mmlu_pro": "3246f828d438b9930efe00bd5ecca07e380576181bf9db52cd136f63452f5e5a",
    "ifbench": "50e906c7833948b2e4848ae23ad959d0ea2556dae4911b302d7ea1f464b5949b",
}
MMLU_PRO_REWARD_BEFORE = "06ef4b912601fec829bed0e225902d9dca0941a958300c53d719eb5b187ac639"
MMLU_PRO_SUFFIX_BEFORE = "9fa8f9fe38d5612f43418025f8efe3bc84daa1022b9914f789cb57cddfcd9822"


def _crown_pools():
    items = {
        "ifeval": [BenchmarkItem(f"if{i}", f"Write {i}.", {"instruction_ids": ["punctuation:no_comma"], "kwargs": [{}]})
                   for i in range(30)],
        "lcb": [BenchmarkItem(f"lcb{i}", f"Print {i}.", {"tests": [{"input": "", "output": str(i)}]}) for i in range(30)],
        "maths": [BenchmarkItem(f"aime{i}", f"What is {i}+0?", {"answer": str(i)}) for i in range(30)],
        "beyond_aime": [BenchmarkItem(f"{i}", f"What is {i}+1?", {"answer": str(i + 1)}) for i in range(30)],
        "mmlu_pro": _mmlu_pool(40),
        "ifbench": [BenchmarkItem(f"ifb{i}", f"Spell {i}.", {"instruction_ids": ["format:no_whitespace"], "kwargs": [{}]})
                    for i in range(30)],
    }  # fmt: skip
    return {name: (lambda v=v: list(v)) for name, v in items.items()}


def crown_fingerprint() -> dict[str, str]:
    """sha256 per crown benchmark of its grader source and its records on the fixture pools (10 items each)."""
    out = {}
    loaders = _crown_pools()
    sizes = dict(gates.GATE_SIZES)
    try:
        for name in loaders:
            gates.GATE_SIZES[name] = 10
        for name in ("ifeval", "lcb", "maths", "beyond_aime", "mmlu_pro", "ifbench"):
            gate_set = gates.build_gate_set(name, gates.public_gate_seed(), loaders)
            blob = json.dumps([gate_set.reward_function.reward_func, gate_set.records], sort_keys=True)
            out[name] = hashlib.sha256(blob.encode()).hexdigest()
    finally:
        gates.GATE_SIZES.clear()
        gates.GATE_SIZES.update(sizes)
    return out


def test_the_crown_benchmarks_are_byte_identical_to_before():
    assert crown_fingerprint() == CROWN_FINGERPRINT_BEFORE
    assert hashlib.sha256(inspect.getsource(mmlu_pro.mmlu_pro_reward).encode()).hexdigest() == MMLU_PRO_REWARD_BEFORE
    assert hashlib.sha256(mmlu_pro.PROMPT_SUFFIX.encode()).hexdigest() == MMLU_PRO_SUFFIX_BEFORE
    assert gates.GATE_REWARDS["ifeval"]().reward_func == gates.if_constraints_reward_function().reward_func
    assert stages.spec(stages.Stage.CODE).boss_benchmarks == ("ifeval", "maths", "beyond_aime", "lcb", "mmlu_pro", "ifbench")


def test_the_recompute_tool_draws_the_mcq_term_from_the_published_if_seed():
    from ops.tools.side_tournament import recompute_pool_draw

    seeds = {"stages": [{"stage": "maths", "seed": "m"}, {"stage": "if", "seed": "if-seed"}]}
    term = recompute_pool_draw.mcq_term_draw(seeds, build=lambda seed: gates.build_mcq_term_set(seed, LOADERS))
    expected = gates.build_mcq_term_set("if-seed", LOADERS)
    assert term["question_ids"] == expected.question_ids and term["records_hash"] == expected.records_hash
    assert term["cells"] == expected.cells and term["set_hash"] == expected.set_hash
    with pytest.raises(recompute_pool_draw.DrawMismatch):
        recompute_pool_draw.mcq_term_draw({"stages": [{"stage": "maths", "seed": "m"}]})


def test_gpqa_joins_the_scanned_benchmarks_and_the_hash_file_can_gain_a_benchmark():
    from ops.tools.side_tournament import benchmark_hashes
    from validator.side_tournament import contamination

    assert "gpqa" in contamination.SCAN_BENCHMARKS
    assert all("gpqa" in names for names in contamination.POOL_BENCHMARKS.values())
    text = "an entirely unusual sentence about quantum chromodynamics and the gluon field strength tensor in detail today"
    base = contamination.build_index({"mmlu_pro": [BenchmarkItem("1", "Which planet is the largest in our solar system?")]})
    merged = benchmark_hashes.add_benchmarks(base, {"gpqa": [BenchmarkItem("g", text)]})
    assert merged.names == ("mmlu_pro", "gpqa") and merged.items == {"mmlu_pro": 1, "gpqa": 1}
    assert list(merged.hashes) == sorted(merged.hashes) and "gpqa" in set(merged.match(text).values())
