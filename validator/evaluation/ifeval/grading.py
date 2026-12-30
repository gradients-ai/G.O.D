"""The IFEval part of the Affine task's GRPO evaluation: the vendored prompts, grading answers and the part's score.

Each sample's answer (grpo_generation.answer_text: the text after the last </think>, as the Affine part grades) is
graded by lm-eval's IFEval grader, strict and loose. The part's score is prompt-level strict accuracy: a sample scores 1
when it follows every instruction of its prompt, else 0, averaged over the prompt's samples and then over the prompts.
A sample the loop rule stopped, still unfinished at the generation time limit, or stopped at the token cap is not graded
and scores 0 on every instruction. No torch or vLLM; the vendored grader (nltk, langdetect, immutabledict) is imported
on first use, so this module imports without them.
"""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import validator.evaluation.constants as vcst
from core.logging import get_logger
from validator.evaluation.evaluation_logging import EvalProgress
from validator.evaluation.grpo_rewards import progress_reporter
from validator.evaluation.grpo_rewards import run_in_workers


logger = get_logger(__name__)

IFEVAL_DATA_PATH = Path(__file__).with_name("ifeval_input_data.jsonl")


class IfevalRow(BaseModel):
    key: int
    prompt: str
    instruction_id_list: list[str]
    kwargs: list[dict[str, Any]]


class IfevalGrade(BaseModel):
    """One answer, graded. strict / loose: every instruction followed (prompt level)."""

    strict: bool
    loose: bool
    instructions_strict: list[bool]
    instructions_loose: list[bool]


class IfevalPart(BaseModel):
    """The IFEval part of a result. per_prompt_losses: 1 - each prompt's mean strict sample score, in row order."""

    prompt_strict: float
    prompt_loose: float
    instruction_strict: float
    instruction_loose: float
    per_prompt_losses: list[float]


class IfevalChunk(BaseModel):
    """Answers graded together in one worker task: (row, answer) pairs."""

    rows: list[IfevalRow]
    answers: list[str]


def data_sha256(path: Path = IFEVAL_DATA_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ifeval_rows(path: Path = IFEVAL_DATA_PATH, expected_sha256: str = vcst.IFEVAL_DATA_SHA256) -> list[IfevalRow]:
    """The vendored prompts in file order. ValueError when the file is not the pinned one."""
    digest = data_sha256(path)
    if digest != expected_sha256:
        raise ValueError(f"{path} has sha256 {digest}, expected {expected_sha256}")
    return [IfevalRow.model_validate(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def grade_answer(row: IfevalRow, answer: str) -> IfevalGrade:
    """The answer graded as lm-eval's ifeval task grades a response (process_results: strict, then loose).

    An instruction whose data leaves an argument unset or invalid draws it at random when it is built (key 1129's
    letter "!" is replaced by a random letter), so the random module is seeded with the prompt's key first: every
    answer to a prompt is graded against the same draw. The caller's random state is restored afterwards.
    """
    from validator.evaluation.ifeval import utils

    example = utils.InputExample(
        key=row.key, instruction_id_list=row.instruction_id_list, prompt=row.prompt, kwargs=row.kwargs
    )
    state = random.getstate()
    random.seed(row.key)
    try:
        strict = utils.test_instruction_following_strict(example, answer)
        loose = utils.test_instruction_following_loose(example, answer)
    finally:
        random.setstate(state)
    return IfevalGrade(
        strict=strict.follow_all_instructions,
        loose=loose.follow_all_instructions,
        instructions_strict=strict.follow_instruction_list,
        instructions_loose=loose.follow_instruction_list,
    )


def unscored_grade(row: IfevalRow) -> IfevalGrade:
    """What a sample that is not graded (looped or unfinished) scores: no instruction followed."""
    failed = [False] * len(row.instruction_id_list)
    return IfevalGrade(strict=False, loose=False, instructions_strict=failed, instructions_loose=list(failed))


def grade_chunk(chunk: IfevalChunk) -> list[IfevalGrade]:
    return [grade_answer(row, answer) for row, answer in zip(chunk.rows, chunk.answers, strict=True)]


def grade_in_workers(
    rows: list[IfevalRow],
    answers: list[list[str | None]],
    processes: int,
    label: str,
    timeout_seconds: float = vcst.IFEVAL_GRADING_TIMEOUT_SECONDS,
) -> list[list[IfevalGrade]]:
    """answers[row][sample] graded, in the same shape; an answer of None (an unscored sample) is not graded and fails
    every instruction. processes=0 grades in this process. GradingFailed as grpo_rewards.run_in_workers raises it.
    Logs EvalProgress lines (stage "grpo ifeval grading", in chunks) while it runs."""
    if len(rows) != len(answers):
        raise ValueError(f"{len(rows)} IFEval rows but answers for {len(answers)}")
    pairs = [(row, answer) for row, samples in zip(rows, answers) for answer in samples if answer is not None]
    size = vcst.GRPO_EVAL_GRADING_CHUNK_ROWS * vcst.GRPO_EVAL_SAMPLES_PER_PROMPT
    chunks = [
        IfevalChunk(rows=[row for row, _ in pairs[start : start + size]], answers=[a for _, a in pairs[start : start + size]])
        for start in range(0, len(pairs), size)
    ]
    logger.info(f"{label}: grading {len(pairs)} IFEval samples in {len(chunks)} chunks")
    progress = EvalProgress(len(chunks), "grpo ifeval grading", vcst.EVAL_PROGRESS_LOG_SECONDS, eval_logger=logger)
    if processes <= 0:
        graded_chunks = []
        for chunk in chunks:
            graded_chunks.append(grade_chunk(chunk))
            progress.update()
    else:
        graded_chunks = run_in_workers(grade_chunk, chunks, processes, timeout_seconds, on_progress=progress_reporter(progress))
        progress.update(len(chunks) - progress.done)
    progress.finish()
    flat = iter(grade for chunk in graded_chunks for grade in chunk)
    return [
        [unscored_grade(row) if answer is None else next(flat) for answer in samples] for row, samples in zip(rows, answers)
    ]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarise(grades: list[list[IfevalGrade]]) -> IfevalPart:
    """Prompt level: per prompt the mean over its samples, then the mean over prompts. Instruction level: over every
    (sample, instruction) pair, as lm-eval aggregates it."""
    if not grades or any(not samples for samples in grades):
        raise ValueError("every IFEval prompt needs at least one sample")
    strict_by_prompt = [_mean([float(grade.strict) for grade in samples]) for samples in grades]
    loose_by_prompt = [_mean([float(grade.loose) for grade in samples]) for samples in grades]
    flat = [grade for samples in grades for grade in samples]
    return IfevalPart(
        prompt_strict=_mean(strict_by_prompt),
        prompt_loose=_mean(loose_by_prompt),
        instruction_strict=_mean([float(followed) for grade in flat for followed in grade.instructions_strict]),
        instruction_loose=_mean([float(followed) for grade in flat for followed in grade.instructions_loose]),
        per_prompt_losses=[1.0 - score for score in strict_by_prompt],
    )


# A response that follows every instruction of the first vendored prompt (key 1000: no commas, 3 highlighted sections,
# at least 300 words): the self-test and the image build grade it, so a broken grader stops before any model is loaded.
SELF_TEST_ANSWER = (
    "*Early life* " + "Raymond was a count in the east and his life was long and full of change " * 8 + "\n"
    "*Regency* " + "He ruled for a young king and made many hard choices about war and peace " * 8 + "\n"
    "*Legacy* " + "Writers later judged him in very different ways and the debate goes on today " * 8
)


# Two checks of the parts key 1000 never runs: nltk's sentence tokenizer (punkt_tab) and langdetect.
SELF_TEST_SENTENCE_ROW = IfevalRow(
    key=0,
    prompt="Answer in fewer than 3 sentences.",
    instruction_id_list=["length_constraints:number_sentences"],
    kwargs=[{"num_sentences": 3, "relation": "less than"}],
)
SELF_TEST_LANGUAGE_ROW = IfevalRow(
    key=0,
    prompt="Answer in English only.",
    instruction_id_list=["language:response_language"],
    kwargs=[{"language": "en"}],
)
SELF_TEST_ENGLISH = "The weather is warm today. We walked along the river and watched the boats."
SELF_TEST_GERMAN = "Das Wetter ist heute warm. Wir sind am Fluss entlang gelaufen und haben die Boote beobachtet."
SELF_TEST_FOUR_SENTENCES = "It rained. Then it stopped. The sun came out. We went home."


def self_test(rows: list[IfevalRow]) -> None:
    """ValueError unless the grader passes SELF_TEST_ANSWER on the first row and fails an empty answer, counts sentences
    (punkt_tab) and detects the language (langdetect) as expected."""
    checks = [
        grade_answer(rows[0], SELF_TEST_ANSWER).strict,
        not grade_answer(rows[0], "").strict,
        grade_answer(SELF_TEST_SENTENCE_ROW, SELF_TEST_ENGLISH).strict,
        not grade_answer(SELF_TEST_SENTENCE_ROW, SELF_TEST_FOUR_SENTENCES).strict,
        grade_answer(SELF_TEST_LANGUAGE_ROW, SELF_TEST_ENGLISH).strict,
        not grade_answer(SELF_TEST_LANGUAGE_ROW, SELF_TEST_GERMAN).strict,
    ]
    if not all(checks):
        raise ValueError(f"the IFEval grader does not grade its known examples as expected: {checks}")
