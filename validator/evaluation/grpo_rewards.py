"""Reward-function plumbing shared by both GRPO evaluators: loading and validating each function, parsing the extra
column, calling a function with or without extra data, and the weights.

evaluators/grpo.py (the within-batch TRL evaluator) uses the TRL wrappers built here; evaluators/grpo_absolute.py
scores samples with call_reward_function and grades in worker processes with grade_in_workers, which is bounded in wall
time and raises GradingFailed when its workers die or run past the bound. Its pool (run_in_workers) also grades the
Affine task's IFEval samples (ifeval/grading.py). Reward functions run in
the main thread of whichever process calls them, never in a thread: math-verify's timeouts use signals.

No torch, vLLM or TRL here, so the module imports in the GRPO evaluator image and in the tests.
"""

import json
import math
import multiprocessing
import numbers
import time
from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures import wait
from concurrent.futures.process import BrokenProcessPool
from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict

import validator.evaluation.constants as vcst
from core.logging import get_logger
from core.models.reward_models import RewardFunction
from validator.evaluation.evaluation_logging import EvalProgress
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.rewards.functions import supports_extra_data
from validator.tasks.rewards.functions import validate_reward_function


logger = get_logger(__name__)


class RewardFunctionFailed(RuntimeError):
    """A reward function raised or returned something other than one finite number per completion.

    It is never scored as zero. On the absolute path it is the task's fault, not the submission's: the repo's entry is
    an evaluation error (re-queued, then held for a human), never the miner's failed evaluation.
    """


class GradingFailed(RuntimeError):
    """Grading did not finish: a worker process died (or its initializer raised) or grading ran past
    GRPO_EVAL_GRADING_TIMEOUT_SECONDS. Never the submission's fault: the repo's entry is an evaluation error."""


class LoadedRewardFunction(BaseModel):
    """One of the task's reward functions, compiled and validated, with its weight and results key."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: int
    name: str
    weight: float
    func: Callable
    supports_extra: bool


def reward_function_name(reward_function: RewardFunction, index: int) -> str:
    return getattr(reward_function, "name", f"reward_func_{index}")


def reward_function_key(reward_function: RewardFunction, index: int, weight: float) -> str:
    """The key a function's rewards are reported under, as the within-batch evaluator has always written it."""
    return f"{reward_function_name(reward_function, index)}_weight_{weight:.2f}"


def load_reward_functions(reward_functions: list[RewardFunction], sample_rows: list[dict] | None) -> list[LoadedRewardFunction]:
    """Compile and validate every function on sample_rows (dicts with the prompt and extra_data columns).

    ValueError on the first invalid function. Validation runs the function, so a missing library it imports in its body
    fails here, before any model is loaded.
    """
    weights = [rf.reward_weight for rf in reward_functions]
    logger.info(f"Processing {len(reward_functions)} reward functions")
    logger.info(f"Using weights directly: {weights}")

    loaded = []
    for index, reward_function in enumerate(reward_functions):
        is_valid, error_msg, func = validate_reward_function(reward_function.reward_func, sample_rows)
        if not is_valid:
            logger.error(f"Invalid reward function:\n{reward_function.reward_func}")
            logger.error(f"Validation error message: {error_msg}")
            raise ValueError(f"Invalid reward function: {error_msg}")

        weight = weights[index]
        name = reward_function_key(reward_function, index, weight)
        loaded.append(
            LoadedRewardFunction(index=index, name=name, weight=weight, func=func, supports_extra=supports_extra_data(func))
        )
        logger.info(f"Using reward function {index}: {reward_function_name(reward_function, index)} with weight {weight:.4f}")
    return loaded


def reward_weights(loaded: list[LoadedRewardFunction]) -> dict[str, float]:
    """Results key -> weight, the `weights` entry of a result."""
    return {function.name: function.weight for function in loaded}


def parse_extra_data(values: list[Any]) -> list[Any]:
    """The extra column parsed from JSON per row. A string that is not JSON is kept as it is, with a warning."""
    parsed = []
    for item in values:
        if isinstance(item, str):
            try:
                parsed.append(json.loads(item))
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse extra_data as JSON: {item[:100]}...")
                parsed.append(item)
        else:
            parsed.append(item)
    return parsed


def call_reward_function_with_kwargs(func: Callable, completions: list, kwargs: dict) -> list:
    """The TRL evaluator's call: with TRL's kwargs (which carry the extra column when the dataset has one), and without
    them when the function does not take them."""
    try:
        return func(completions, **kwargs)
    except TypeError:
        return func(completions)


class TrlRewardWrappers(BaseModel):
    """Reward functions wrapped for TRL's GRPOTrainer, and the rewards they captured, keyed by results key."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    wrappers: list[Callable]
    names: list[str]
    weights: list[float]
    captured_rewards: dict[str, list[float]]
    raw_rewards: dict[str, list[float]]


def build_trl_reward_wrappers(loaded: list[LoadedRewardFunction], has_extra_column: bool) -> TrlRewardWrappers:
    """Wrap each function for TRL: record the raw rewards, return and record the weighted ones."""
    names = [function.name for function in loaded]
    # The wrappers record into the model's own dicts: pydantic copies containers it is given, so dicts built first and
    # passed in would not be the ones the caller reads.
    result = TrlRewardWrappers(
        wrappers=[],
        names=names,
        weights=[function.weight for function in loaded],
        captured_rewards={name: [] for name in names},
        raw_rewards={name: [] for name in names},
    )
    captured_rewards = result.captured_rewards
    raw_rewards = result.raw_rewards

    def log_progress(func_name, raw_results, weighted_results):
        if len(captured_rewards[func_name]) % 20 == 0:
            avg_raw = sum(raw_results) / len(raw_results) if raw_results else 0
            avg_weighted = sum(weighted_results) / len(weighted_results) if weighted_results else 0
            total_count = len(captured_rewards[func_name])
            logger.info(
                f"🏆 {func_name}: batch_avg_raw={avg_raw:.4f}, batch_avg_weighted={avg_weighted:.4f}, total_samples={total_count}"
            )

    def create_wrapper(original_func, func_name, weight, supports_extra):
        if supports_extra and has_extra_column:

            def wrapper(completions, **kwargs):
                logger.debug(f"🔧 Calling {func_name} with {len(completions)} completions")

                logger.info(f"🔍 {func_name}: TRL kwargs keys = {list(kwargs.keys())}")

                # TRL already passes extra_data in kwargs - don't double-pass it
                extra_data_from_trl = kwargs.get(STANDARD_GRPO_EXTRA_COLUMN)
                if extra_data_from_trl:
                    logger.info(f"🔍 {func_name}: extra_data from TRL = {str(extra_data_from_trl[0])[:100]}...")

                raw_results = call_reward_function_with_kwargs(original_func, completions, kwargs)

                logger.info(f"🔍 {func_name}: returned scores = {raw_results[:3]}... (showing first 3)")
                raw_rewards[func_name].extend(raw_results)
                weighted_results = [r * weight for r in raw_results]
                captured_rewards[func_name].extend(weighted_results)
                log_progress(func_name, raw_results, weighted_results)
                return weighted_results
        else:

            def wrapper(completions, **kwargs):
                logger.debug(f"🔧 Calling {func_name} with {len(completions)} completions (no extra_data)")
                raw_results = call_reward_function_with_kwargs(original_func, completions, kwargs)
                raw_rewards[func_name].extend(raw_results)
                weighted_results = [r * weight for r in raw_results]
                captured_rewards[func_name].extend(weighted_results)
                log_progress(func_name, raw_results, weighted_results)
                return weighted_results

        return wrapper

    result.wrappers.extend(create_wrapper(f.func, f.name, f.weight, f.supports_extra) for f in loaded)
    return result


def call_reward_function(function: LoadedRewardFunction, completions: list[str], extra_data: list[Any] | None) -> list[float]:
    """Raw rewards of one function on completions; extra_data (parsed, one per completion) only when it takes it.

    RewardFunctionFailed when the function raises, or returns anything but one finite number per completion. A bool is
    a number, as validate_reward_function accepts it: True is 1.0, False is 0.0.
    """
    try:
        if function.supports_extra and extra_data is not None:
            rewards = function.func(completions, extra_data=extra_data)
        else:
            rewards = function.func(completions)
    except Exception as e:
        raise RewardFunctionFailed(f"reward function {function.name} raised {type(e).__name__}: {e}") from e
    if not isinstance(rewards, list) or len(rewards) != len(completions):
        got = f"{len(rewards)} values" if isinstance(rewards, list) else type(rewards).__name__
        raise RewardFunctionFailed(f"reward function {function.name} returned {got} for {len(completions)} completions")
    for reward in rewards:
        if not isinstance(reward, numbers.Real) or not math.isfinite(reward):
            raise RewardFunctionFailed(f"reward function {function.name} returned a non-finite or non-numeric reward: {reward!r}")
    return [float(reward) for reward in rewards]


class GradingChunk(BaseModel):
    """Rows graded together: per row, its samples' answer texts and its parsed extra data (None: the task has no extra
    column, and no function is given extra data)."""

    completions: list[list[str]]
    extra_data: list[Any] | None = None


def grade_chunk(loaded: list[LoadedRewardFunction], chunk: GradingChunk) -> list[list[list[float]]]:
    """Raw rewards indexed [row][sample][function], each function called once over the chunk's flattened samples."""
    flat_completions = [text for samples in chunk.completions for text in samples]
    flat_extra = (
        None
        if chunk.extra_data is None
        else [extra for samples, extra in zip(chunk.completions, chunk.extra_data) for _ in samples]
    )
    per_function = [call_reward_function(function, flat_completions, flat_extra) for function in loaded]

    graded = []
    position = 0
    for samples in chunk.completions:
        graded.append([[rewards[position + j] for rewards in per_function] for j in range(len(samples))])
        position += len(samples)
    return graded


_WORKER_FUNCTIONS: list[LoadedRewardFunction] = []


def _init_grading_worker(reward_functions: list[RewardFunction], sample_rows: list[dict] | None) -> None:
    global _WORKER_FUNCTIONS
    _WORKER_FUNCTIONS = load_reward_functions(reward_functions, sample_rows)


def _grade_chunk_in_worker(chunk: GradingChunk) -> list[list[list[float]]]:
    try:
        return grade_chunk(_WORKER_FUNCTIONS, chunk)
    except RewardFunctionFailed as e:
        # Re-raised as a plain message: the original cause may not pickle back to the parent.
        raise RewardFunctionFailed(str(e)) from None


def _stop_workers(executor: ProcessPoolExecutor) -> None:
    """Kill every worker at once (a hung reward function never returns) and drop the queued chunks."""
    for process in list((getattr(executor, "_processes", None) or {}).values()):
        if process.is_alive():
            process.kill()
    executor.shutdown(wait=False, cancel_futures=True)


def grade_in_workers(
    reward_functions: list[RewardFunction],
    sample_rows: list[dict] | None,
    chunks: list[GradingChunk],
    processes: int,
    timeout_seconds: float = vcst.GRPO_EVAL_GRADING_TIMEOUT_SECONDS,
) -> list[list[list[float]]]:
    """grade_chunk over every chunk, rows in order. processes=0 grades in this process's main thread, unbounded.

    Each worker compiles and validates the functions itself (exec'd functions do not pickle). Worker processes are
    spawned, and run each chunk in their main thread. RewardFunctionFailed when a function fails on a chunk; GradingFailed
    when a worker dies or its initializer raises (a broken pool), or when all chunks are not graded within timeout_seconds.
    On any failure the workers are killed.
    """
    progress = EvalProgress(len(chunks), "grpo grading", vcst.EVAL_PROGRESS_LOG_SECONDS, eval_logger=logger)
    if processes <= 0:
        loaded = load_reward_functions(reward_functions, sample_rows)
        graded_rows = []
        for chunk in chunks:
            graded_rows.extend(grade_chunk(loaded, chunk))
            progress.update()
        progress.finish()
        return graded_rows
    graded_chunks = run_in_workers(
        _grade_chunk_in_worker,
        chunks,
        processes,
        timeout_seconds,
        initializer=_init_grading_worker,
        initargs=(reward_functions, sample_rows),
        on_progress=progress_reporter(progress),
    )
    progress.update(len(chunks) - progress.done)
    progress.finish()
    return [row for chunk in graded_chunks for row in chunk]


def progress_reporter(progress: EvalProgress) -> Callable[[int], None]:
    """An on_progress for run_in_workers that moves progress to the number of items done."""

    def report(items_done: int) -> None:
        if items_done > progress.done:
            progress.update(items_done - progress.done)

    return report


def run_in_workers(
    function: Callable[[Any], Any],
    items: list[Any],
    processes: int,
    timeout_seconds: float,
    initializer: Callable | None = None,
    initargs: tuple = (),
    on_progress: Callable[[int], None] | None = None,
) -> list[Any]:
    """function over every item in spawned worker processes (each in its main thread), results in item order.

    GradingFailed when a worker dies or its initializer raises, or when every item is not done within timeout_seconds;
    an exception function raises is re-raised as it is. On any failure the workers are killed. on_progress, when given,
    is called with the number of items done (below the total) every GRPO_EVAL_GRADING_PROGRESS_LOG_SECONDS while items
    are pending; the caller writes the final count.
    """
    executor = ProcessPoolExecutor(
        max_workers=processes,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initializer,
        initargs=initargs,
    )
    deadline = time.monotonic() + timeout_seconds
    try:
        futures = [executor.submit(function, item) for item in items]
        pending = set(futures)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FutureTimeoutError()
            step = remaining if on_progress is None else min(remaining, vcst.GRPO_EVAL_GRADING_PROGRESS_LOG_SECONDS)
            done, pending = wait(pending, timeout=step, return_when=FIRST_EXCEPTION)
            for future in done:
                if future.exception() is not None:
                    future.result()
            if pending and on_progress is not None:
                on_progress(len(futures) - len(pending))
        results = [future.result() for future in futures]
    except FutureTimeoutError:
        _stop_workers(executor)
        raise GradingFailed(f"grading {len(items)} chunks ran past {timeout_seconds:.0f} s; the workers were killed") from None
    except BrokenProcessPool as e:
        _stop_workers(executor)
        raise GradingFailed(f"a grading worker died or could not start: {e}") from None
    except BaseException:
        _stop_workers(executor)
        raise
    executor.shutdown(wait=True)
    return results
