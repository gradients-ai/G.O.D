"""Evaluation progress lines: the EvalProgress helper, the Trainer callback, and the formats the ops dashboard parses."""

import importlib
import logging
import re
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest

from validator.evaluation.evaluation_logging import EvalProgress
from validator.evaluation.evaluation_logging import log_model_start
from validator.evaluation.quant_loss import QuantEvalExample
from validator.evaluation.quant_loss import score_examples


PROGRESS_LINE = re.compile(
    r"Eval progress \[([^\]]+)\]: (\d+)/(\d+) \(([\d.]+)%\), elapsed (\d+)s, ETA (\d+s|\?)(?:, running (\w+)=(\S+))?"
)
MODEL_LINE = re.compile(r"Evaluating model (\d+)/(\d+): (\S+)")


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _progress_lines(caplog) -> list[str]:
    return [line for line in _lines(caplog) if line.startswith("Eval progress")]


def test_lines_match_the_dashboard_format_exactly(caplog):
    caplog.set_level(logging.INFO)
    clock = FakeClock()
    progress = EvalProgress(4, "quant loss", 10, "eval_loss", clock=clock)
    clock.now += 30
    progress.update(1, 0.5)
    clock.now += 30
    progress.update(3, 0.25)
    progress.finish(0.25)

    lines = _progress_lines(caplog)
    assert lines == [
        "Eval progress [quant loss]: 0/4 (0.0%), elapsed 0s, ETA ?",
        "Eval progress [quant loss]: 1/4 (25.0%), elapsed 30s, ETA 90s, running eval_loss=0.500000",
        "Eval progress [quant loss]: 4/4 (100.0%), elapsed 60s, ETA 0s, running eval_loss=0.250000",
    ]
    for line in lines:
        assert PROGRESS_LINE.fullmatch(line), line
    match = PROGRESS_LINE.fullmatch(lines[1])
    assert match.groups() == ("quant loss", "1", "4", "25.0", "30", "90s", "eval_loss", "0.500000")


def test_model_line_format(caplog):
    caplog.set_level(logging.INFO)
    log_model_start(logging.getLogger("test"), 2, 3, "org/model-v1.5")

    assert _lines(caplog) == ["Evaluating model 2/3: org/model-v1.5"]
    assert MODEL_LINE.fullmatch(_lines(caplog)[0]).groups() == ("2", "3", "org/model-v1.5")


def test_rate_limited_to_the_interval(caplog):
    caplog.set_level(logging.INFO)
    clock = FakeClock()
    progress = EvalProgress(100, "instruct kl", 60, "kl", clock=clock)
    for _ in range(10):
        clock.now += 5
        progress.update()
    assert len(_progress_lines(caplog)) == 1  # only the start line: 50 s < 60 s

    clock.now += 10
    progress.update()
    clock.now += 1
    progress.update()
    lines = _progress_lines(caplog)
    assert len(lines) == 2
    assert lines[1].startswith("Eval progress [instruct kl]: 11/100 (11.0%), elapsed 60s, ETA 485s")


def test_finish_writes_one_final_line_and_the_total_is_not_written_twice(caplog):
    caplog.set_level(logging.INFO)
    progress = EvalProgress(2, "image eval", 0, "eval_loss", clock=FakeClock())
    progress.update(1, 1.0)
    progress.update(1, 2.0)  # reaches the total: left to finish()
    progress.finish(2.0)
    progress.finish(3.0)

    assert [PROGRESS_LINE.fullmatch(line).group(2) for line in _progress_lines(caplog)] == ["0", "1", "2"]


def test_unknown_or_zero_total(caplog):
    caplog.set_level(logging.INFO)
    for total in (0, None):
        progress = EvalProgress(total, "grpo grading", 0, clock=FakeClock())
        progress.update(3)
        progress.finish()
    lines = _progress_lines(caplog)
    assert lines[:3] == [
        "Eval progress [grpo grading]: 0/0 (0.0%), elapsed 0s, ETA ?",
        "Eval progress [grpo grading]: 3/0 (0.0%), elapsed 0s, ETA ?",
        "Eval progress [grpo grading]: 3/0 (0.0%), elapsed 0s, ETA ?",
    ]
    assert lines[3:] == lines[:3]
    assert all(PROGRESS_LINE.fullmatch(line) for line in lines)


def test_running_value_is_lazy_and_left_out_when_missing(caplog):
    caplog.set_level(logging.INFO)
    calls = []

    def value():
        calls.append(1)
        return float("nan") if len(calls) == 1 else 0.125

    clock = FakeClock()
    progress = EvalProgress(10, "dpo per-pair", 60, "dpo_loss", clock=clock)
    progress.update(1, value)
    assert calls == []  # no line written, so the value was never read
    clock.now += 60
    progress.update(1, value)
    progress.update(1, None)
    progress.finish(value)

    lines = _progress_lines(caplog)
    assert lines[1] == "Eval progress [dpo per-pair]: 2/10 (20.0%), elapsed 60s, ETA 240s"
    assert lines[2].endswith(", running dpo_loss=0.125000")


def test_quant_score_logs_progress_without_changing_the_score(caplog):
    caplog.set_level(logging.INFO)

    class Engine:
        def prompt_logprobs(self, token_ids):
            return [None] + [-0.5] * (len(token_ids) - 1)

    examples = [QuantEvalExample(input_ids=[1, 2, 3], labels=[-100, 2, 3])] * 3
    score = score_examples(Engine(), examples)

    assert score.eval_loss == 0.5
    lines = _progress_lines(caplog)
    assert lines[0] == "Eval progress [quant loss]: 0/3 (0.0%), elapsed 0s, ETA ?"
    assert PROGRESS_LINE.fullmatch(lines[-1]).group(2, 3, 7, 8) == ("3", "3", "eval_loss", "0.500000")


@pytest.fixture
def common(monkeypatch):
    """validator.evaluation.common with the training stack it imports stubbed; only torch must be real."""
    pytest.importorskip("torch")
    pytest.importorskip("tenacity")

    class TrainerCallback:
        pass

    stubs = {
        "axolotl": {},
        "axolotl.utils": {},
        "axolotl.utils.dict": {"DictDefault": dict},
        "accelerate": {},
        "accelerate.utils": {"find_executable_batch_size": lambda **kwargs: (lambda function: function)},
        "peft": {"AutoPeftModelForCausalLM": object},
        "transformers": {"AutoModelForCausalLM": object, "AutoTokenizer": object, "TrainerCallback": TrainerCallback},
    }
    for name, attributes in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "validator.evaluation.common", raising=False)
    module = importlib.import_module("validator.evaluation.common")
    yield module
    sys.modules.pop("validator.evaluation.common", None)


class FakeTrainer:
    def __init__(self, losses):
        self.losses = list(losses)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        import torch

        return torch.tensor(self.losses.pop(0)), None, None


def test_callback_total_from_eval_dataloader_and_batch_weighted_running_loss(common, caplog):
    import torch

    caplog.set_level(logging.INFO)
    batches = [
        {"input_ids": torch.zeros(2, 5, dtype=torch.long)},
        {"input_ids": torch.zeros(1, 5, dtype=torch.long)},
        {"input_ids": torch.zeros(1, 5, dtype=torch.long)},
    ]
    trainer = FakeTrainer([1.0, 4.0, float("nan")])
    callback = common.ProgressLoggerCallback(log_interval_seconds=0, stage="instruct eval")
    callback.attach(trainer)

    control = SimpleNamespace()
    for batch in batches:
        loss, _, _ = trainer.prediction_step(None, batch, False, ignore_keys=None)
        assert callback.on_prediction_step(None, None, control, eval_dataloader=batches) is control
    callback.on_evaluate(None, None, control)

    lines = _progress_lines(caplog)
    assert [PROGRESS_LINE.fullmatch(line).group(1, 2, 3) for line in lines] == [
        ("instruct eval", "0", "3"),
        ("instruct eval", "1", "3"),
        ("instruct eval", "2", "3"),
        ("instruct eval", "3", "3"),
    ]
    assert lines[1].endswith(", running eval_loss=1.000000")
    # (1.0 * 2 rows + 4.0 * 1 row) / 3 rows; the NaN batch is left out.
    assert lines[2].endswith(", running eval_loss=2.000000")
    assert lines[3].endswith(", running eval_loss=2.000000")


def test_callback_starts_afresh_on_the_next_run(common, caplog):
    import torch

    caplog.set_level(logging.INFO)
    batch = {"input_ids": torch.zeros(1, 2, dtype=torch.long)}
    callback = common.ProgressLoggerCallback(log_interval_seconds=0, stage="dpo eval")
    control = SimpleNamespace()
    for loss in (10.0, 2.0):
        trainer = callback.attach(FakeTrainer([loss]))
        trainer.prediction_step(None, batch, False)
        callback.on_prediction_step(None, None, control, eval_dataloader=[batch])
        callback.on_evaluate(None, None, control)

    finals = [line for line in _progress_lines(caplog) if " 1/1 " in line]
    assert finals[0].endswith("running eval_loss=10.000000")
    assert finals[1].endswith("running eval_loss=2.000000")


def test_callback_running_value_replaces_the_loss(common, caplog):
    caplog.set_level(logging.INFO)
    rewards = [0.25, 0.75]
    callback = common.ProgressLoggerCallback(
        log_interval_seconds=0, stage="grpo eval", metric="reward", running_value=lambda: sum(rewards) / len(rewards)
    )
    control = SimpleNamespace()
    callback.on_prediction_step(None, None, control, eval_dataloader=[1, 2])
    callback.on_evaluate(None, None, control)

    lines = _progress_lines(caplog)
    assert lines[1].startswith("Eval progress [grpo eval]: 1/2 (50.0%), elapsed ")
    assert PROGRESS_LINE.fullmatch(lines[1]).group(7, 8) == ("reward", "0.500000")


def test_callback_without_a_dataloader_length(common, caplog):
    caplog.set_level(logging.INFO)
    callback = common.ProgressLoggerCallback(log_interval_seconds=0)
    control = SimpleNamespace()
    callback.on_prediction_step(None, None, control, eval_dataloader=iter([1, 2]))
    callback.on_evaluate(None, None, control)

    assert [PROGRESS_LINE.fullmatch(line).group(2, 3, 6) for line in _progress_lines(caplog)] == [
        ("0", "0", "?"),
        ("1", "0", "?"),
        ("1", "0", "?"),
    ]


def test_a_failing_running_value_never_raises():
    def broken():
        raise RuntimeError("boom")

    progress = EvalProgress(4, "quant loss", 0, "eval_loss", logging.getLogger("test"))
    progress.update(1, broken)
    progress.finish(broken)
