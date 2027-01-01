"""IFEval on the Affine task: the vendored data and grader, the combined score and vector, the fingerprint, the
evaluator with IFEval on and off, and the dispatch that turns it on only for Affine tasks."""

import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import validator.evaluation.constants as vcst
import validator.scoring.constants as scoring_cst
import validator.scoring.tasks as scoring_tasks
from core.models.dataset_models import GrpoDatasetType
from core.models.dataset_models import InstructTextDatasetType
from core.models.grpo_eval_models import GrpoEvalReport
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from validator.evaluation import grpo_rewards
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.grpo_generation import GrpoGenerationJob
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.grpo_generation import self_test_rows
from validator.evaluation.grpo_rewards import grade_in_workers
from validator.evaluation.grpo_rewards import load_reward_functions
from validator.evaluation.grpo_scoring import combine_affine_ifeval
from validator.evaluation.grpo_scoring import grpo_eval_set_fingerprint
from validator.evaluation.ifeval import grading
from validator.evaluation.ifeval.grading import IfevalGrade
from validator.evaluation.ifeval.grading import IfevalRow
from validator.tasks.models import GrpoRawTask
from validator.tasks.models import InstructTextRawTask
from validator.tournament.thresholds import PASS_RATE_RULE
from validator.tournament.thresholds import compare_paired_losses


FIXTURES = Path(__file__).parent / "fixtures"


def _grader_available() -> bool:
    try:
        import nltk

        nltk.data.find("tokenizers/punkt_tab")
        import immutabledict  # noqa: F401
        import langdetect  # noqa: F401
    except (ImportError, LookupError):
        return False
    return True


needs_grader = pytest.mark.skipif(not _grader_available(), reason="nltk punkt_tab, langdetect or immutabledict missing")


# The data.


def test_the_vendored_data_is_the_pinned_file():
    assert grading.data_sha256() == vcst.IFEVAL_DATA_SHA256
    rows = grading.load_ifeval_rows()
    assert len(rows) == 541
    assert len({row.key for row in rows}) == 541
    assert all(len(row.instruction_id_list) == len(row.kwargs) >= 1 for row in rows)


def test_a_changed_data_file_is_refused(tmp_path):
    changed = tmp_path / "ifeval_input_data.jsonl"
    changed.write_bytes(grading.IFEVAL_DATA_PATH.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="sha256"):
        grading.load_ifeval_rows(changed)


# The grader: one passing and one failing answer per instruction of the data.

CASES = [
    ("punctuation:no_comma", {}, "No commas here at all.", "One, two."),
    ("change_case:english_lowercase", {}, "all of this is lower case text", "Not lower case"),
    ("change_case:english_capital", {}, "ALL OF THIS IS IN CAPITAL LETTERS", "Mostly lower case"),
    ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "HELLO BIG world", "hello"),
    ("keywords:existence", {"keywords": ["apple", "pear"]}, "An apple and a pear.", "Just an apple."),
    ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "This is good.", "This is bad."),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat and cat", "one cat"),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "at least"}, "zig zag", "zag"),
    (
        "language:response_language",
        {"language": "en"},
        "This answer is written in plain English for you.",
        "Ceci est une réponse écrite en français.",
    ),
    ("length_constraints:number_words", {"num_words": 5, "relation": "less than"}, "one two three", "one two three four five"),
    ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "less than"}, "Just one.", "One. Two. Three."),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "first\n***\nsecond", "only one paragraph"),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
        "First part.\n\nThen the second.",
        "First part.\n\nNext the second.",
    ),
    ("detectable_content:number_placeholders", {"num_placeholders": 1}, "Dear [name],", "Dear friend,"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hello.\nP.S. bye", "Hello."),
    ("detectable_format:json_format", {}, '{"a": 1}', "not json"),
    ("detectable_format:title", {}, "<<A title>>\nText.", "No title."),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n* two", "* one"),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and *two*", "*one* only"),
    (
        "detectable_format:multiple_sections",
        {"section_spliter": "SECTION", "num_sections": 2},
        "SECTION 1\nfoo\nSECTION 2\nbar",
        "SECTION 1\nfoo",
    ),
    ("detectable_format:constrained_response", {}, "My answer is yes.", "Perhaps."),
    ("startend:end_checker", {"end_phrase": "Any other questions?"}, "Done. Any other questions?", "Done."),
    ("startend:quotation", {}, '"All quoted."', "Not quoted."),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "Say hi. Hi!", "Hi!"),
    ("combination:two_responses", {}, "First answer.\n******\nSecond answer.", "One answer."),
]


def test_the_cases_cover_every_instruction_of_the_data():
    used = {instruction for row in grading.load_ifeval_rows() for instruction in row.instruction_id_list}
    assert {case[0] for case in CASES} == used


def _row(instruction: str, kwargs: dict, key: int = 1) -> IfevalRow:
    return IfevalRow(key=key, prompt="Say hi.", instruction_id_list=[instruction], kwargs=[kwargs])


@needs_grader
@pytest.mark.parametrize("instruction, kwargs, passing, failing", CASES, ids=[case[0] for case in CASES])
def test_each_instruction_passes_and_fails_as_expected(instruction, kwargs, passing, failing):
    row = _row(instruction, kwargs)
    assert grading.grade_answer(row, passing).strict
    assert not grading.grade_answer(row, failing).strict


@needs_grader
def test_an_empty_answer_follows_nothing():
    grade = grading.grade_answer(_row("punctuation:no_comma", {}), "   ")
    assert (grade.strict, grade.loose, grade.instructions_strict) == (False, False, [False])


@needs_grader
def test_loose_grading_forgives_markdown_and_a_first_line():
    row = _row("startend:quotation", {})
    grade = grading.grade_answer(row, 'Sure, here it is:\n"All quoted."')
    assert (grade.strict, grade.loose) == (False, True)


def _parity_responses(row: IfevalRow) -> list[str]:
    """The synthetic responses the stored lm-eval grades were made from, per prompt."""
    p = row.prompt
    words = " ".join(["word"] * 320)
    return [
        p,
        p.lower().replace(",", ""),
        p.upper(),
        '"' + p.replace(",", "") + '"',
        json.dumps({"answer": p[:80]}),
        "*Section one* " + words + "\n\n***\n\n*Section two* " + words[:400] + "\nP.S. thanks",
        "My answer is yes.\n* one\n* two\n* three\nSECTION 1\nfoo\nSECTION 2\nbar [address] [name]",
        "<<Title>>\n\n" + p[:200] + "\n\nIs there anything else I can help with?",
    ]


@needs_grader
def test_the_grades_match_lm_eval_on_fifty_prompts():
    """Stored from lm-eval 0.4.13's own lm_eval.tasks.ifeval.utils.process_results (langdetect seeded with 0 and random
    seeded with the prompt key before each call, as grade_answer does) on 8 synthetic responses each of every 11th
    prompt."""
    rows = {row.key: row for row in grading.load_ifeval_rows()}
    expected = [json.loads(line) for line in (FIXTURES / "ifeval_lm_eval_grades.jsonl").read_text().splitlines()]
    assert len(expected) == 400 and len({case["key"] for case in expected}) == 50

    for case in expected:
        row = rows[case["key"]]
        grade = grading.grade_answer(row, _parity_responses(row)[case["variant"]])
        assert (grade.strict, grade.loose, grade.instructions_strict, grade.instructions_loose) == (
            case["strict"],
            case["loose"],
            case["instructions_strict"],
            case["instructions_loose"],
        ), case


@needs_grader
def test_a_random_argument_is_drawn_the_same_way_for_every_answer_and_leaves_random_alone():
    # Key 1129 asks for 6 "!", which is not a letter: the instruction draws a random letter.
    row = next(row for row in grading.load_ifeval_rows() if row.key == 1129)
    answer = "Sunnis! " * 3 + "abcdefghijklmnopqrstuvwxyz " * 6
    random.seed(7)
    before = random.random()
    random.seed(7)

    grades = {grading.grade_answer(row, answer).model_dump_json() for _ in range(5)}

    assert len(grades) == 1
    assert random.random() == before


@needs_grader
def test_the_self_test_answer_passes_the_first_prompt():
    grading.self_test(grading.load_ifeval_rows())


@needs_grader
def test_grading_in_workers_matches_inline_and_logs_progress(monkeypatch):
    rows = [_row("punctuation:no_comma", {}, key=1), _row("keywords:existence", {"keywords": ["apple"]}, key=2)]
    answers = [["no comma", "a, b", None], ["apple", None, "pear"]]
    lines = []
    monkeypatch.setattr(grading.logger, "info", lines.append)

    inline = grading.grade_in_workers(rows, answers, processes=0, label="org/repo")
    in_workers = grading.grade_in_workers(rows, answers, processes=2, label="org/repo")

    assert inline == in_workers
    assert [[grade.strict for grade in samples] for samples in inline] == [[True, False, False], [True, False, False]]
    assert lines[0] == "org/repo: grading 4 IFEval samples in 1 chunks"
    assert lines[-1].startswith("Eval progress [grpo ifeval grading]: 1/1 (100.0%)")


def test_run_in_workers_reports_progress_while_it_waits(monkeypatch):
    monkeypatch.setattr(vcst, "GRPO_EVAL_GRADING_PROGRESS_LOG_SECONDS", 0.05)
    seen = []

    results = grpo_rewards.run_in_workers(_slow_square, [1, 2, 3], 1, 60, on_progress=seen.append)

    assert results == [1, 4, 9]
    assert seen and all(0 <= done < 3 for done in seen)


def _slow_square(value: int) -> int:
    import time

    time.sleep(0.3)
    return value * value


def test_a_summary_is_prompt_level_then_instruction_level():
    def grade(strict: bool, instructions: list[bool]) -> IfevalGrade:
        return IfevalGrade(strict=strict, loose=True, instructions_strict=instructions, instructions_loose=instructions)

    part = grading.summarise(
        [
            [grade(True, [True, True]), grade(False, [True, False])],
            [grade(False, [False]), grade(False, [False])],
        ]
    )

    assert part.prompt_strict == pytest.approx(0.25)
    assert part.prompt_loose == pytest.approx(1.0)
    assert part.instruction_strict == pytest.approx(3 / 6)
    assert part.per_prompt_losses == pytest.approx([0.5, 1.0])


# The combined score and vector.


@pytest.mark.parametrize(
    "affine_losses, ifeval_losses",
    [([0.25, 0.75], [0.0, 0.75]), ([1.0] * 500, [0.0] * 541), ([0.1 * (i % 10) for i in range(500)], [0.5] * 541)],
)
def test_the_score_is_affine_plus_half_ifeval_and_the_vector_mean_is_one_and_a_half_minus_it(affine_losses, ifeval_losses):
    combined = combine_affine_ifeval(affine_losses, ifeval_losses, vcst.IFEVAL_WEIGHT)

    affine = 1 - sum(affine_losses) / len(affine_losses)
    ifeval = 1 - sum(ifeval_losses) / len(ifeval_losses)
    assert vcst.IFEVAL_WEIGHT == 0.5
    assert combined.eval_loss == pytest.approx(affine + 0.5 * ifeval)
    assert (combined.affine_score, combined.ifeval_score) == pytest.approx((affine, ifeval))
    assert combined.ifeval_adjustment == pytest.approx(0.5 * ifeval)
    assert len(combined.per_example_losses) == len(affine_losses) + len(ifeval_losses)
    mean = sum(combined.per_example_losses) / len(combined.per_example_losses)
    assert mean == pytest.approx(1.5 - combined.eval_loss)


def test_the_vector_weights_come_from_the_real_counts():
    combined = combine_affine_ifeval([0.5] * 3, [1.0] * 1, 0.5)

    # N = 4: Affine entries 4/3 x loss, the IFEval entry 0.5 x 4/1 x loss.
    assert combined.per_example_losses == pytest.approx([2 / 3, 2 / 3, 2 / 3, 2.0])


def test_the_score_ranges_from_zero_to_one_and_a_half():
    assert combine_affine_ifeval([1.0] * 5, [1.0] * 5, 0.5).eval_loss == pytest.approx(0.0)
    assert combine_affine_ifeval([0.0] * 5, [0.0] * 5, 0.5).eval_loss == pytest.approx(1.5)


def test_the_paired_test_on_combined_vectors_reads_the_gap_in_the_score():
    rng = random.Random(0)
    boss_affine = [rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]) for _ in range(500)]
    boss_ifeval = [rng.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(541)]
    challenger_affine = [max(0.0, loss - 0.25) if i % 3 == 0 else loss for i, loss in enumerate(boss_affine)]
    challenger_ifeval = [max(0.0, loss - 0.25) if i % 2 == 0 else loss for i, loss in enumerate(boss_ifeval)]
    boss = combine_affine_ifeval(boss_affine, boss_ifeval, 0.5)
    challenger = combine_affine_ifeval(challenger_affine, challenger_ifeval, 0.5)

    paired = compare_paired_losses(boss.per_example_losses, challenger.per_example_losses, rule=PASS_RATE_RULE)

    assert paired.n_examples == 1041
    assert paired.mean_gap_nats == pytest.approx(challenger.eval_loss - boss.eval_loss)
    assert paired.challenger_won and not paired.is_draw
    swapped = compare_paired_losses(challenger.per_example_losses, boss.per_example_losses, rule=PASS_RATE_RULE)
    assert not swapped.challenger_won


# The fingerprint.

CONSTANT_FN = "def r(completions, **kwargs):\n    return [1.0 for _ in completions]\n"
FUNCTIONS = [RewardFunction(reward_func=CONSTANT_FN, reward_weight=1.0)]
ROWS = rows_from_records([{"prompt": "Q0"}], GrpoDatasetType(field_prompt="prompt"))


def _fingerprint(**kwargs) -> str:
    return grpo_eval_set_fingerprint(FUNCTIONS, generation_settings(), "Solve it.", "a" * 64, ROWS, **kwargs)


def test_the_fingerprint_without_ifeval_is_unchanged():
    # The hash main gave before IFEval existed, for the same inputs.
    assert _fingerprint() == "8b4ca6a3726d23329244141f04930c3c"
    assert _fingerprint() == _fingerprint(ifeval_weight=None)
    assert _fingerprint() == grpo_eval_set_fingerprint(FUNCTIONS, generation_settings(), "Solve it.", "a" * 64, ROWS)


def test_the_fingerprint_changes_with_ifeval_its_weight_its_data_and_its_grader(monkeypatch):
    on = _fingerprint(ifeval_weight=0.5)
    assert on != _fingerprint()
    assert _fingerprint(ifeval_weight=0.25) != on
    monkeypatch.setattr(vcst, "IFEVAL_DATA_SHA256", "0" * 64)
    other_data = _fingerprint(ifeval_weight=0.5)
    monkeypatch.undo()
    monkeypatch.setattr(vcst, "IFEVAL_GRADER_VERSION", "another grader")
    other_grader = _fingerprint(ifeval_weight=0.5)
    assert len({on, other_data, other_grader}) == 3


# The evaluator.

BASE, REPO = "org/base", "org/repo"
ANSWER_FN = """def answer_reward(completions, extra_data=None, **kwargs):
    import json
    scores = []
    for completion, item in zip(completions, extra_data or [None] * len(completions)):
        if isinstance(item, str):
            item = json.loads(item)
        scores.append(1.0 if isinstance(item, dict) and str(item.get("answer")) in completion else 0.0)
    return scores
"""
RECORDS = [{"prompt": "Q0", "extra_data": '{"answer": "10"}'}, {"prompt": "Q1", "extra_data": '{"answer": "11"}'}]
IFEVAL_ROWS = [_row("punctuation:no_comma", {}, key=1), _row("punctuation:no_comma", {}, key=2)]


def _dataset_type(ifeval_weight: float | None = None) -> GrpoDatasetType:
    return GrpoDatasetType(
        field_prompt="prompt",
        extra_column="extra_data",
        system_prompt="Solve it.",
        reward_functions=[RewardFunction(reward_func=ANSWER_FN, reward_weight=1.0)],
        ifeval_weight=ifeval_weight,
    )


def _sample(text: str, **flags) -> GrpoSample:
    return GrpoSample(text=f"<think>thinking, with, commas</think>{text}", capped=False, **flags)


# Affine rows: 3 of 4 and 1 of 4 right (A = 0.5). IFEval rows: 4 of 4 and 1 of 4 follow "no comma" (I = 0.625); one
# IFEval sample looped and is not graded.
TASK_SAMPLES = [
    [_sample("10"), _sample("10"), _sample("10"), _sample("9")],
    [_sample("11"), _sample("0"), _sample("0"), _sample("0")],
]
IFEVAL_SAMPLES = [
    [_sample("fine"), _sample("fine"), _sample("fine"), _sample("fine")],
    [_sample("fine"), _sample("a, b"), _sample("c, d"), _sample("fine", looped=True)],
]


class Recorder:
    def __init__(self, samples):
        self.samples = samples
        self.jobs: list[GrpoGenerationJob] = []

    def __call__(self, job: GrpoGenerationJob) -> GrpoGenerationOutput:
        self.jobs.append(job)
        return GrpoGenerationOutput(
            is_finetune=True,
            chat_template_sha256="a" * 64,
            prompt_opens_reasoning=[False] * len(self.samples),
            samples=self.samples,
        )


def _no_comma(answer: str) -> IfevalGrade:
    followed = "," not in answer
    return IfevalGrade(strict=followed, loose=followed, instructions_strict=[followed], instructions_loose=[followed])


def _fake_ifeval_grader(calls: list):
    def grade(rows, answers, label):
        calls.append((rows, answers, label))
        return [
            [grading.unscored_grade(row) if answer is None else _no_comma(answer) for answer in samples]
            for row, samples in zip(rows, answers)
        ]

    return grade


def _evaluate(dataset_type, samples, ifeval_calls=None):
    rows = rows_from_records(RECORDS, dataset_type)
    loaded = load_reward_functions(dataset_type.reward_functions, self_test_rows(rows))
    generate = Recorder(samples)

    def grade(chunks):
        return grade_in_workers(dataset_type.reward_functions, self_test_rows(rows), chunks, processes=0)

    kwargs = {}
    if ifeval_calls is not None:
        kwargs = {"ifeval_rows": IFEVAL_ROWS, "grade_ifeval": _fake_ifeval_grader(ifeval_calls)}
    result = grpo_absolute.evaluate_repo(REPO, BASE, rows, dataset_type, loaded, "task-1", generate, grade, **kwargs)
    return result, generate


def test_with_ifeval_its_prompts_follow_the_tasks_without_the_system_prompt():
    _, generate = _evaluate(_dataset_type(0.5), TASK_SAMPLES + IFEVAL_SAMPLES, ifeval_calls=[])

    (job,) = generate.jobs
    assert job.prompts == ["Q0", "Q1", "Say hi.", "Say hi."]
    assert job.prompt_system_prompts() == ["Solve it.", "Solve it.", None, None]
    assert job.settings == generation_settings()


def test_with_ifeval_the_result_combines_both_parts_and_reports_each():
    calls = []
    result, _ = _evaluate(_dataset_type(0.5), TASK_SAMPLES + IFEVAL_SAMPLES, ifeval_calls=calls)

    (rows, answers, label), = calls
    assert label == REPO and rows == IFEVAL_ROWS
    # Only the answer after </think> is graded; the looped sample is not graded at all.
    assert answers == [["fine"] * 4, ["fine", "a, b", "c, d", None]]
    assert result["eval_loss"] == pytest.approx(0.5 + 0.5 * 0.625)
    assert result["per_example_losses"] == pytest.approx([2 * 0.25, 2 * 0.75, 0.5 * 2 * 0.0, 0.5 * 2 * 0.75])
    assert sum(result["per_example_losses"]) / 4 == pytest.approx(1.5 - result["eval_loss"])
    report = result["grpo"]
    assert report["n_prompts"] == 2
    ifeval = report["ifeval"]
    assert ifeval["affine_score"] == pytest.approx(0.5)
    assert (ifeval["ifeval_prompt_strict"], ifeval["ifeval_prompt_loose"]) == pytest.approx((0.625, 0.625))
    assert ifeval["ifeval_instruction_strict"] == pytest.approx(0.625)
    assert ifeval["ifeval_adjustment"] == pytest.approx(0.3125)
    assert (ifeval["ifeval_weight"], ifeval["n_prompts"], ifeval["loop_rate"]) == (0.5, 2, pytest.approx(1 / 8))
    assert (ifeval["data_sha256"], ifeval["grader_version"]) == (vcst.IFEVAL_DATA_SHA256, vcst.IFEVAL_GRADER_VERSION)
    # The Affine part's breakdown is the Affine part's alone.
    assert result["final_raw_rewards"] == {"reward_func_0_weight_1.00": 0.5}
    assert result["eval_set_fingerprint"] == grpo_eval_set_fingerprint(
        _dataset_type().reward_functions,
        generation_settings(),
        "Solve it.",
        "a" * 64,
        rows_from_records(RECORDS, _dataset_type()),
        ifeval_weight=0.5,
    )


def test_without_ifeval_the_result_is_what_it_was():
    result, generate = _evaluate(_dataset_type(), TASK_SAMPLES)

    (job,) = generate.jobs
    assert (job.prompts, job.system_prompts) == (["Q0", "Q1"], None)
    assert result["eval_loss"] == pytest.approx(0.5)
    assert result["per_example_losses"] == pytest.approx([0.25, 0.75])
    assert "ifeval" not in result["grpo"]
    assert result["eval_set_fingerprint"] == grpo_eval_set_fingerprint(
        _dataset_type().reward_functions,
        generation_settings(),
        "Solve it.",
        "a" * 64,
        rows_from_records(RECORDS, _dataset_type()),
    )


def _ifeval_answers(ifeval_samples) -> list[list[str | None]]:
    calls = []
    _evaluate(_dataset_type(0.5), TASK_SAMPLES + ifeval_samples, ifeval_calls=calls)
    (_, answers, _), = calls
    return answers


def test_a_capped_ifeval_sample_fails_every_instruction_with_or_without_its_reasoning_closed():
    capped_closed = GrpoSample(text="<think>done</think>fine", capped=True)
    capped_open = GrpoSample(text="<think>still thinking fine", capped=True)
    samples = [[capped_closed, capped_open, _sample("fine"), _sample("fine")], [_sample("fine")] * 4]

    answers = _ifeval_answers(samples)

    assert answers[0] == [None, None, "fine", "fine"]
    grades = grading.grade_in_workers(IFEVAL_ROWS, answers, processes=0, label=REPO) if _grader_available() else None
    if grades is not None:
        assert [(grade.strict, grade.loose) for grade in grades[0][:2]] == [(False, False), (False, False)]


def test_an_uncapped_sample_without_a_closing_tag_is_graded_on_its_whole_text():
    # A non-thinking model: no </think>, finished on a stop token.
    plain = GrpoSample(text="A plain answer without commas", capped=False)
    samples = [[plain] * 4, [_sample("fine")] * 4]

    assert _ifeval_answers(samples)[0] == ["A plain answer without commas"] * 4


def test_with_ifeval_a_short_generation_is_an_evaluation_error():
    result, _ = _evaluate(_dataset_type(0.5), TASK_SAMPLES, ifeval_calls=[])

    assert "wrong number of samples" in result[grpo_absolute.EVALUATION_ERROR_RESULT_KEY]


def test_ifeval_without_its_rows_is_refused():
    with pytest.raises(ValueError, match="IFEval rows"):
        _evaluate(_dataset_type(0.5), TASK_SAMPLES + IFEVAL_SAMPLES)


def test_the_generation_job_needs_one_system_prompt_per_prompt():
    settings = generation_settings()
    with pytest.raises(ValueError, match="system prompts"):
        GrpoGenerationJob(
            repo=REPO, original_model=BASE, prompts=["a", "b"], system_prompts=[None], seed_key="k", settings=settings
        )
    job = GrpoGenerationJob(
        repo=REPO, original_model=BASE, prompts=["a", "b"], system_prompt="S", seed_key="k", settings=generation_settings()
    )
    assert job.prompt_system_prompts() == ["S", "S"]


def test_grading_fits_in_the_margin_with_ifeval():
    assert (
        vcst.GRPO_EVAL_GRADING_TIMEOUT_SECONDS + vcst.IFEVAL_GRADING_TIMEOUT_SECONDS
        < vcst.GRPO_EVAL_GENERATION_TIMEOUT_MARGIN_SECONDS
    )


# Serialisation: without IFEval the dataset type and the report serialise as they did before the fields existed.


def test_the_dataset_type_without_the_weight_serialises_as_before():
    dataset_type = GrpoDatasetType(field_prompt="prompt", system_prompt="S")

    assert "ifeval_weight" not in dataset_type.model_dump_json()
    assert GrpoDatasetType.model_validate_json(_dataset_type(0.5).model_dump_json()).ifeval_weight == 0.5


def test_the_report_without_ifeval_serialises_as_before():
    report = GrpoEvalReport(n_prompts=1, samples_per_prompt=4, capped_rate=0.0, generation=generation_settings())

    assert "ifeval" not in report.model_dump_json() and "ifeval" not in report.model_dump()


# The dispatch: only an Affine task's evaluation scores IFEval.


def _grpo_task(created_at=None) -> GrpoRawTask:
    from datetime import datetime
    from uuid import uuid4

    return GrpoRawTask(
        task_id=uuid4(),
        model_id="org/model",
        ds="ds",
        field_prompt="prompt",
        system_prompt="Solve it.",
        reward_functions=FUNCTIONS,
        status=TaskStatus.LOOKING_FOR_NODES,
        is_organic=False,
        account_id=uuid4(),
        hours_to_complete=2,
        created_at=created_at or datetime(2027, 1, 4, 8, 0),
    )


@pytest.mark.parametrize("is_affine, expected", [(True, vcst.IFEVAL_WEIGHT), (False, None)])
async def test_the_evaluation_dataset_type_carries_the_weight_only_on_an_affine_task(monkeypatch, is_affine, expected):
    lookup = AsyncMock(return_value=is_affine)
    monkeypatch.setattr(scoring_tasks, "is_affine_task", lookup)
    task = _grpo_task()

    dataset_type = await scoring_tasks.evaluation_dataset_type(task, "db")

    assert lookup.await_args.args == (task.task_id, "db")
    assert dataset_type.ifeval_weight == expected
    assert dataset_type.model_dump(exclude={"ifeval_weight"}) == scoring_tasks._get_dataset_type(task).model_dump()
    # The training request's dataset type never carries it.
    assert scoring_tasks._get_dataset_type(task).ifeval_weight is None


async def test_an_affine_task_created_before_the_cutoff_is_scored_without_ifeval(monkeypatch):
    from datetime import datetime

    monkeypatch.setattr(scoring_tasks, "is_affine_task", AsyncMock(return_value=True))
    # A 28 December Affine task, evaluated after the deploy: the same scale as its opponents, no IFEval.
    task = _grpo_task(created_at=datetime(2026, 12, 28, 9, 0))

    assert (await scoring_tasks.evaluation_dataset_type(task, "db")).ifeval_weight is None
    edge = _grpo_task(created_at=scoring_cst.AFFINE_TASK_IFEVAL_AND_PRIZE_EFFECTIVE_FROM)
    assert (await scoring_tasks.evaluation_dataset_type(edge, "db")).ifeval_weight == vcst.IFEVAL_WEIGHT


async def test_a_task_that_is_not_grpo_is_unchanged(monkeypatch):
    monkeypatch.setattr(scoring_tasks, "is_affine_task", AsyncMock(return_value=True))
    task = InstructTextRawTask.model_construct(task_type=scoring_tasks.TaskType.INSTRUCTTEXTTASK, task_id="t")
    monkeypatch.setattr(scoring_tasks, "_get_dataset_type", lambda _task: InstructTextDatasetType())

    assert await scoring_tasks.evaluation_dataset_type(task, "db") == InstructTextDatasetType()


async def test_the_test_evaluation_runs_with_the_evaluation_dataset_type(monkeypatch):
    affine = GrpoDatasetType(ifeval_weight=vcst.IFEVAL_WEIGHT)
    monkeypatch.setattr(scoring_tasks, "get_nodes_assigned_to_task", AsyncMock(return_value=[SimpleNamespace(hotkey="A")]))
    monkeypatch.setattr(scoring_tasks, "_undecoded_freeform_hotkeys", AsyncMock(return_value=[]))
    monkeypatch.setattr(scoring_tasks, "evaluation_dataset_type", AsyncMock(return_value=affine))
    pool = AsyncMock(return_value=[])
    monkeypatch.setattr(scoring_tasks, "process_miners_pool", pool)
    monkeypatch.setattr(scoring_tasks, "_persist_raw_task_results", AsyncMock())

    await scoring_tasks.evaluate_and_score_hotkeys(_grpo_task(), ["A"], 2, SimpleNamespace(psql_db="db"))

    assert pool.await_args.args[-1] is affine


def _result_with(ifeval):
    return SimpleNamespace(grpo=SimpleNamespace(ifeval=ifeval), eval_set_fingerprint="f", per_example_losses=[0.5])


def _ifeval_part(**overrides):
    part = {
        "ifeval_weight": vcst.IFEVAL_WEIGHT,
        "data_sha256": vcst.IFEVAL_DATA_SHA256,
        "grader_version": vcst.IFEVAL_GRADER_VERSION,
    }
    part.update(overrides)
    return SimpleNamespace(**part)


def test_a_result_must_carry_the_ifeval_part_it_was_asked_for():
    from validator.evaluation.result_processing import grpo_absolute_output_gap

    weight = vcst.IFEVAL_WEIGHT
    assert grpo_absolute_output_gap(_result_with(_ifeval_part()), weight) is None
    # A stale evaluator image drops the unknown field and scores the Affine data only.
    assert "no IFEval part" in grpo_absolute_output_gap(_result_with(None), weight)
    assert "weight" in grpo_absolute_output_gap(_result_with(_ifeval_part(ifeval_weight=0.25)), weight)
    assert "data" in grpo_absolute_output_gap(_result_with(_ifeval_part(data_sha256="0" * 64)), weight)
    assert "grader" in grpo_absolute_output_gap(_result_with(_ifeval_part(grader_version="old")), weight)
    # Not asked for: none expected, and one that came anyway is not scored either.
    assert grpo_absolute_output_gap(_result_with(None)) is None
    assert "not asked for" in grpo_absolute_output_gap(_result_with(_ifeval_part()))




async def test_the_affine_compression_task_never_carries_the_weight(monkeypatch):
    # The Affine compression task carries a GRPO dataset type and an Affine build too; only the GRPO task scores IFEval.
    monkeypatch.setattr(scoring_tasks, "is_affine_task", AsyncMock(return_value=True))
    grpo_dataset_type = scoring_tasks._get_dataset_type(_grpo_task())
    monkeypatch.setattr(scoring_tasks, "_get_dataset_type", lambda _task: grpo_dataset_type)
    task = _grpo_task().model_copy(update={"task_type": scoring_tasks.TaskType.QUANTFREEFORMTASK})

    assert (await scoring_tasks.evaluation_dataset_type(task, "db")).ifeval_weight is None
