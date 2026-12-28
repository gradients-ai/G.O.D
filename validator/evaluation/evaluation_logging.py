import json
import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable


_BASILICA_LOG_LINE_OFFSETS: dict[str, int] = {}


class EvalProgress:
    """Progress lines for one evaluation loop, in the one format the ops dashboard parses:

        Eval progress [<stage>]: <done>/<total> (<pct>%), elapsed <s>s, ETA <s>s|?[, running <metric>=<value>]

    A line is written when the loop starts (0/total), at most every log_interval_seconds while it runs, and once by
    finish(). An unknown total is written as 0, with 0.0% and ETA ?. The stage is a short lowercase label without "]".
    The running value may be a number or a zero-argument callable, which is only called when a line is written (so a
    value that costs a device sync is read at most once per line); None or a non-finite value leaves the metric out.

    Standard library only, so the quant and image evaluator images can import it.
    """

    def __init__(
        self,
        total: int | None,
        stage: str,
        log_interval_seconds: float,
        metric: str | None = None,
        eval_logger: logging.Logger | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.total = total if total and total > 0 else 0
        self.stage = stage.replace("]", "")
        self.log_interval_seconds = log_interval_seconds
        self.metric = metric
        self.logger = eval_logger or logging.getLogger(__name__)
        self.clock = clock
        self.done = 0
        self.started = clock()
        self.finished = False
        self.log()

    def update(self, n: int = 1, value=None) -> None:
        self.done += n
        # At the total the line is left to finish(), so the last line is not written twice.
        reached = bool(self.total) and self.done >= self.total
        if not reached and self.clock() - self.last_logged >= self.log_interval_seconds:
            self.log(value)

    def finish(self, value=None) -> None:
        """The final line; later calls write nothing."""
        if not self.finished:
            self.finished = True
            self.log(value)

    def log(self, value=None) -> None:
        """Never raises: a logging problem must not fail an evaluation."""
        try:
            now = self.clock()
            self.last_logged = now
            self.logger.info(self.line(now, value))
        except Exception as e:
            self.logger.debug(f"Eval progress line for {self.stage} not written: {e!r}")

    def line(self, now: float, value=None) -> str:
        elapsed = max(now - self.started, 0.0)
        percent = 100 * self.done / self.total if self.total else 0.0
        if self.total and self.done >= self.total:
            eta = "0s"
        elif self.total and self.done > 0:
            eta = f"{elapsed / self.done * (self.total - self.done):.0f}s"
        else:
            eta = "?"
        text = f"Eval progress [{self.stage}]: {self.done}/{self.total} ({percent:.1f}%), elapsed {elapsed:.0f}s, ETA {eta}"
        if self.metric is not None:
            if callable(value):
                value = value()
            if isinstance(value, (int, float)) and math.isfinite(value):
                text += f", running {self.metric}={value:.6f}"
        return text


def log_model_start(eval_logger: logging.Logger, index: int, total: int, repo: str) -> None:
    """The line each evaluator's main loop writes before a model, parsed by the ops dashboard."""
    eval_logger.info(f"Evaluating model {index}/{total}: {repo}")


def configure_eval_logging() -> None:
    """Configure root logger for eval containers (stderr, replaces existing handlers)."""
    level_name = os.getenv("EVAL_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    fmt = "%(asctime)s %(levelname)s %(name)s - %(message)s"
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt))
    root = logging.getLogger()
    root.setLevel(level)
    for existing in root.handlers[:]:
        root.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass
    root.addHandler(handler)

def _log_eval_step(eval_logger: logging.Logger, step: str, **fields) -> None:
    field_text = " ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
    eval_logger.info(f"eval_step={step} {field_text}".rstrip())

def clean_basilica_log_line(raw_line: str) -> str:
    line = raw_line.strip()
    if not line:
        return ""
    line = re.sub(r"^data:\s*", "", line).rstrip(", ")
    for _ in range(2):
        try:
            parsed = json.loads(line)
        except Exception:
            break

        if isinstance(parsed, dict):
            extracted = parsed.get("message") or parsed.get("log") or parsed.get("data")
            if isinstance(extracted, str) and extracted.strip():
                line = extracted.strip()
                continue
            line = str(parsed)
            break

        if isinstance(parsed, str):
            line = parsed.strip()
            continue

        line = str(parsed)
        break
    if "\\u001b" in line or "\\x1b" in line:
        try:
            line = bytes(line, "utf-8").decode("unicode_escape")
        except Exception:
            pass

    line = re.sub(r"\x1B\[[0-?]*[ -/]*[@-~]", "", line)
    line = re.sub(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?\]\s*", "", line)
    line = re.sub(r"\s+", " ", line).strip()
    return line

def log_basilica_logs_block(eval_logger: logging.Logger, repo: str, deployment_name: str, deployment) -> None:
    try:
        raw_logs = deployment.logs()
    except Exception as e:
        eval_logger.warning(f"[BASILICA_LOG_FETCH_FAILED] repo={repo} deployment={deployment_name} error={e}")
        return

    if not raw_logs:
        eval_logger.info(f"[BASILICA_LOGS] repo={repo} deployment={deployment_name} lines=0 message=\"no logs returned\"")
        return

    if isinstance(raw_logs, bytes):
        raw_logs = raw_logs.decode("utf-8", errors="replace")

    lines = []
    for raw_line in str(raw_logs).splitlines():
        cleaned = clean_basilica_log_line(raw_line)
        if cleaned:
            lines.append(cleaned)

    if not lines:
        eval_logger.info(
            f"[BASILICA_LOGS] repo={repo} deployment={deployment_name} lines=0 "
            "message=\"log payload present but no parsable lines\""
        )
        return

    previous_count = _BASILICA_LOG_LINE_OFFSETS.get(deployment_name, 0)
    if previous_count > len(lines):
        previous_count = 0
    new_lines = lines[previous_count:]
    _BASILICA_LOG_LINE_OFFSETS[deployment_name] = len(lines)

    if not new_lines:
        eval_logger.info(
            f"[BASILICA_LOGS] repo={repo} deployment={deployment_name} new_lines=0 total_lines={len(lines)}"
        )
        return

    eval_logger.info(
        f"[BASILICA_LOGS] repo={repo} deployment={deployment_name} "
        f"new_lines={len(new_lines)} total_lines={len(lines)}"
    )
    for line_number, line in enumerate(new_lines, start=previous_count + 1):
        eval_logger.info(f"[BASILICA_LOG] repo={repo} deployment={deployment_name} line={line_number} | {line}")
