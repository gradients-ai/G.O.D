"""Limits for the read-only Claude agents that review miner repositories.

The agents run the Claude Code CLI with Read/Glob/Grep over a checkout. Two limits apply on top of the tool allowlist:

- `agent_env()`: the CLI process sees only the variables it needs. The SDK merges `ClaudeAgentOptions.env` over the
  validator's own environment, so every other variable is overridden with an empty value.
- `confine_to_cwd_hooks(cwd)`: a PreToolUse hook that denies any tool call whose path resolves (after `~`, `..` and
  symlinks) outside the agent's working directory, and any tool other than Read, Glob and Grep. Hooks run for every
  tool call, including tools already allowed by `allowed_tools`.

`run_review_query(...)` runs one agent query and retries it when the API answers with a transient error
(503 routing_unavailable, 529 overloaded, 429, 5xx), so a few minutes of provider trouble do not fail a review. Given
a model chain (`review_models(...)`), a transient error moves the query to the next model at once; the backoff delay
is waited only after every model in the chain has failed. After one query runs out of attempts, the others in the
outage window try once only, on the first model. A request the provider rejects as invalid (API 400) also moves to the
next model, without a wait. When a query fails for good, `ReviewQueryError` carries the model, the API error and the
last lines the CLI wrote to stderr, instead of only the CLI's exit code.
"""

import asyncio
import collections
import copy
import dataclasses
import os
import random
import re
import time
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.logging import get_logger


logger = get_logger(__name__)

# What the Claude Code CLI needs to start, authenticate and reach the API.
AGENT_ENV_KEEP = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "TERM",
        "TMPDIR",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "NODE_EXTRA_CA_CERTS",
    }
)
# Set by the SDK itself; left alone.
_SDK_OWNED_ENV = frozenset({"CLAUDE_CODE_ENTRYPOINT", "CLAUDE_AGENT_SDK_VERSION", "PWD"})

READ_ONLY_TOOLS = ("Read", "Glob", "Grep")
_PATH_KEYS = ("file_path", "path", "notebook_path")
_GLOB_KEYS = {"Glob": ("pattern",), "Grep": ("glob",)}


# Provider-neutral settings in `.vali.env`, and the Claude Code CLI variable each one is passed to the agent as. The
# provider must speak the Anthropic Messages API (`x-api-key` auth). The ANTHROPIC_* names still work as a fallback.
LLM_API_URL = "LLM_API_URL"
LLM_API_KEY = "LLM_API_KEY"
LLM_SMALL_MODEL = "LLM_SMALL_MODEL"
LLM_REVIEW_MODEL = "LLM_REVIEW_MODEL"
LLM_DIFF_REPORT_MODEL = "LLM_DIFF_REPORT_MODEL"
LLM_REVIEW_FALLBACK_MODELS = "LLM_REVIEW_FALLBACK_MODELS"
_LLM_TO_CLI_ENV = (
    (LLM_API_URL, ("ANTHROPIC_BASE_URL",)),
    (LLM_API_KEY, ("ANTHROPIC_API_KEY",)),
    (LLM_SMALL_MODEL, ("ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL")),
)


def _setting(source, key: str) -> str:
    return (source.get(key) or "").strip()


def llm_credentials_set(environ: dict[str, str] | None = None) -> bool:
    """True when the reviews can authenticate. With `LLM_API_URL` set only `LLM_API_KEY` counts, so a leftover
    Anthropic key is never sent to another provider."""
    source = os.environ if environ is None else environ
    if _setting(source, LLM_API_URL):
        return bool(_setting(source, LLM_API_KEY))
    return bool(_setting(source, LLM_API_KEY) or _setting(source, "ANTHROPIC_API_KEY"))


def model_from_env(var: str, default: str) -> str:
    """Model name for a review: `var` from the environment when set, else `default`. Read per call, so a changed
    `.vali.env` applies after a restart whatever order the process loads it in."""
    return _setting(os.environ, var) or default


def review_models(var: str, default: str, fallbacks_var: str, default_fallbacks: Sequence[str]) -> list[str]:
    """Models a review tries, in order: `var` (or `default`) first, then the fallbacks from `fallbacks_var` (a
    comma-separated list; `none` turns fallback off) or `default_fallbacks`, without repeats. Read per call."""
    primary = model_from_env(var, default)
    raw = _setting(os.environ, fallbacks_var)
    if raw.lower() == "none":
        fallbacks: Sequence[str] = ()
    elif raw:
        fallbacks = [name.strip() for name in raw.split(",")]
    else:
        fallbacks = default_fallbacks
    return list(dict.fromkeys(name for name in (primary, *fallbacks) if name))


def agent_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """`ClaudeAgentOptions.env` for a review agent: the kept variables as they are, every other one emptied, and the
    LLM_* settings passed on under the CLI's own names."""
    source = dict(os.environ if environ is None else environ)
    env = {key: "" for key in source if key not in AGENT_ENV_KEEP and key not in _SDK_OWNED_ENV}
    env.update({key: value for key, value in source.items() if key in AGENT_ENV_KEEP})
    for llm_key, cli_keys in _LLM_TO_CLI_ENV:
        if value := _setting(source, llm_key):
            env.update({cli_key: value for cli_key in cli_keys})
    if _setting(source, LLM_API_URL) and not _setting(source, LLM_API_KEY):
        env["ANTHROPIC_API_KEY"] = ""
    return env


def _resolves_inside(root: Path, candidate: str) -> bool:
    path = Path(os.path.expanduser(candidate))
    if not path.is_absolute():
        path = root / path
    resolved = Path(os.path.realpath(path))
    return resolved == root or root in resolved.parents


def _glob_escapes(pattern: str) -> bool:
    return pattern.startswith(("/", "~")) or ".." in Path(pattern).parts


def tool_call_denial(root: Path, tool_name: str, tool_input: dict[str, Any]) -> str | None:
    """Why the call is denied, or None when it stays inside `root`. `root` must already be resolved."""
    if tool_name not in READ_ONLY_TOOLS:
        return f"{tool_name} is not available to this review"
    for key in _PATH_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value and not _resolves_inside(root, value):
            return f"{key} {value!r} is outside the repository under review"
    for key in _GLOB_KEYS.get(tool_name, ()):
        value = tool_input.get(key)
        if isinstance(value, str) and value and _glob_escapes(value):
            return f"{key} {value!r} reaches outside the repository under review"
    return None


def confine_to_cwd_hooks(cwd: Path | str) -> dict[str, list]:
    """`ClaudeAgentOptions.hooks` that keep every tool call inside `cwd`."""
    from claude_agent_sdk import HookMatcher

    root = Path(os.path.realpath(cwd))

    async def deny_outside_cwd(input_data: dict[str, Any], tool_use_id: str | None, context: Any) -> dict[str, Any]:
        reason = tool_call_denial(root, input_data.get("tool_name", ""), input_data.get("tool_input") or {})
        if reason is None:
            return {}
        logger.warning(f"Denied review agent tool call: {reason}")
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }

    return {"PreToolUse": [HookMatcher(matcher=None, hooks=[deny_outside_cwd])]}


# Backoff (seconds) between passes over the model chain when the API returns a transient error: five passes over
# ~7.5 minutes of waiting. Within a pass the next model is tried at once; with one model a pass is one attempt.
TRANSIENT_RETRY_DELAYS_S = (30.0, 60.0, 120.0, 240.0)
# After one query has used up every retry, queries started within this window get one pass over the chain with no
# waits, so a long outage costs one backoff in total, not one per pair or per entrant.
OUTAGE_WINDOW_S = 600.0
_TRANSIENT_API_ERROR = re.compile(
    r"API Error: (?:Repeated )?(?:429|5\d\d)\b"
    r"|API Error:[^\n]*?(?:overloaded|request timed out)"
    r"|routing_unavailable|overloaded_error",
    re.IGNORECASE,
)
# A model the provider does not serve (an API 404 naming the model): skipped while another model is left in the chain,
# and left out for `UNSERVED_MODEL_TTL_S` so it is not probed again on every query.
_UNKNOWN_MODEL_ERROR = re.compile(
    r"API Error: 404\b[^\n]*?\bmodel\b|API Error:[^\n]*?not_found_error[^\n]*?\bmodel\b",
    re.IGNORECASE,
)
# The proxy refusing a request for one model (API 400 "The upstream provider rejected the request as invalid"; on
# 28 Dec only claude-opus-5-5 got it from the pinned CLI). The next model in the chain is tried; not remembered.
# Other 400s (context too long, low credit) fail the same way on every model, so they are not skipped.
_REJECTED_REQUEST_ERROR = re.compile(r"API Error: 400\b[^\n]*?upstream provider rejected", re.IGNORECASE)
# Lines of CLI stderr kept for the error message of a failed query.
STDERR_TAIL_LINES = 20
# How long a model answered with a 404 is left out of the chain before it is tried again.
UNSERVED_MODEL_TTL_S = 3600.0
# No new pass over the chain starts once a review has been retrying this long; slow failures (a model that fails
# minutes into the agent run) then stop after about two passes instead of five.
REVIEW_RETRY_DEADLINE_S = 20 * 60.0
_outage_until = 0.0
_unserved_models: dict[str, float] = {}


class ReviewQueryError(RuntimeError):
    """A review query failed with an error that is not retried: the model, the API error and the CLI's stderr tail."""


class TransientReviewError(ReviewQueryError):
    """The API kept returning a transient error after every retry."""


def is_transient_api_error(text: str) -> bool:
    return bool(_TRANSIENT_API_ERROR.search(text or ""))


def is_unknown_model_error(text: str) -> bool:
    return bool(_UNKNOWN_MODEL_ERROR.search(text or ""))


def is_rejected_request_error(text: str) -> bool:
    return bool(_REJECTED_REQUEST_ERROR.search(text or ""))


def _skippable(text: str) -> bool:
    """An error after which the next model in the chain is tried."""
    return is_transient_api_error(text) or is_unknown_model_error(text) or is_rejected_request_error(text)


def _with_stderr(options: Any, sink: Callable[[str], None]) -> Any:
    """`options` with `sink` as its stderr callback, when the options take one and have none set."""
    if options is None or not hasattr(options, "stderr") or getattr(options, "stderr") is not None:
        return options
    if dataclasses.is_dataclass(options):
        return dataclasses.replace(options, stderr=sink)
    options = copy.copy(options)
    options.stderr = sink
    return options


def _failure_text(model: str | None, error_text: str | None, exc: BaseException | None, stderr: Sequence[str]) -> str:
    parts = [f"model {model}" if model else "default model"]
    if error_text:
        parts.append(error_text.strip()[:500])
    if exc is not None:
        parts.append(str(exc).strip()[:300])
    tail = " | ".join(line.strip() for line in stderr if line.strip())
    if tail:
        parts.append(f"stderr: {tail[-1000:]}")
    return "; ".join(parts)


def _with_model(options: Any, model: str) -> Any:
    if options is None or getattr(options, "model", None) == model:
        return options
    if dataclasses.is_dataclass(options):
        return dataclasses.replace(options, model=model)
    options = copy.copy(options)
    options.model = model
    return options


async def _query_once(
    query: Callable[..., AsyncIterator[Any]],
    result_message_cls: type,
    prompt: str,
    options: Any,
    label: str,
    is_failure: Callable[[str], bool] = is_transient_api_error,
) -> tuple[str, str | None]:
    """Final result text, and the error text when the API answered with an error `is_failure` accepts (an exception
    the CLI raises after that error is dropped; any other exception is raised as `ReviewQueryError` naming the model,
    the API error and the CLI's stderr tail). A rejected-request or unserved-model error result that `is_failure` does
    not accept (the last model in the chain) is also raised as `ReviewQueryError`, never returned as a verdict."""
    result_text = ""
    error_text: str | None = None
    model = getattr(options, "model", None)
    stderr: collections.deque[str] = collections.deque(maxlen=STDERR_TAIL_LINES)
    try:
        async for message in query(prompt=prompt, options=_with_stderr(options, stderr.append)):
            if isinstance(message, result_message_cls):
                result_text = message.result or ""
                if message.is_error:
                    error_text = result_text
                    logger.warning(f"{label}: Claude returned an error on {model}: {result_text[:300]}")
    except Exception as exc:
        if error_text is None or not is_failure(error_text):
            detail = _failure_text(model, error_text, exc, stderr)
            logger.error(f"{label}: query failed: {detail}")
            raise ReviewQueryError(f"{label}: {detail}") from exc
    if error_text is not None and is_failure(error_text):
        return result_text, error_text
    if error_text is not None and _skippable(error_text):
        # A rejected request or unserved model on the last model left: a failure, never a verdict.
        detail = _failure_text(model, error_text, None, stderr)
        logger.error(f"{label}: query failed: {detail}")
        raise ReviewQueryError(f"{label}: {detail}")
    return result_text, None


async def run_review_query(
    query: Callable[..., AsyncIterator[Any]],
    result_message_cls: type,
    prompt: str,
    options: Any,
    label: str,
    delays_s: tuple[float, ...] = TRANSIENT_RETRY_DELAYS_S,
    models: Sequence[str] | None = None,
) -> str:
    """Run one agent query and return the final result text.

    On a transient API error (the result message has `is_error` with `API Error: 429/5xx`, `routing_unavailable` or
    `overloaded_error`, after which the CLI usually exits non-zero) the query moves to the next model in `models` at
    once. When every model has failed (one pass), it waits the next delay in `delays_s` (+-20% jitter) and starts a
    new pass from the first model; after `len(delays_s) + 1` passes, or once `REVIEW_RETRY_DEADLINE_S` has passed,
    `TransientReviewError` is raised. During an outage
    window opened by an earlier query that ran out of passes, there is one pass with no waits. A model the provider
    does not serve (an API 404 naming the model) is skipped while another model is left, and not tried again for
    `UNSERVED_MODEL_TTL_S`. A request the provider rejects as invalid (API 400) is skipped the same way, without the
    TTL. On the last model either one raises `ReviewQueryError`. Any other error behaves as before: an error result
    is returned as text, an exception is raised.

    Without `models`, the chain is `options.model` alone, which is the single-model retry with backoff.
    """
    global _outage_until
    chain = list(dict.fromkeys(models or ())) or [getattr(options, "model", None)]
    now = time.monotonic()
    chain = [model for model in chain if _unserved_models.get(model, 0.0) <= now] or chain[-1:]
    in_outage = now < _outage_until
    max_passes = 1 if in_outage else len(delays_s) + 1
    attempts = 0
    failure = ""
    for pass_index in range(max_passes):
        if pass_index:
            if time.monotonic() - now > REVIEW_RETRY_DEADLINE_S:
                break
            delay = delays_s[pass_index - 1] * random.uniform(0.8, 1.2)
            logger.warning(f"{label}: transient API error on every model ({attempts} attempts); retrying in {delay:.0f}s")
            await asyncio.sleep(delay)
        position = 0
        while position < len(chain):
            model = chain[position]
            can_skip = len(chain) > 1
            result_text, error = await _query_once(
                query,
                result_message_cls,
                prompt,
                _with_model(options, model),
                label,
                is_failure=_skippable if can_skip else is_transient_api_error,
            )
            if error is None:
                _outage_until = 0.0
                if model != (models or [model])[0]:
                    logger.warning(f"{label}: answered by fallback model {model}")
                return result_text
            if not is_transient_api_error(error):
                if is_unknown_model_error(error):
                    logger.warning(f"{label}: model {model} is not served by the provider; skipping it")
                    if model is not None:
                        _unserved_models[model] = time.monotonic() + UNSERVED_MODEL_TTL_S
                else:
                    logger.warning(f"{label}: provider rejected the request on {model} ({error[:200]}); skipping it")
                chain.pop(position)
                continue
            attempts += 1
            failure = error
            position += 1
            if position < len(chain):
                logger.warning(f"{label}: transient API error on {model} (attempt {attempts}); trying {chain[position]}")
    _outage_until = time.monotonic() + OUTAGE_WINDOW_S
    raise TransientReviewError(f"{label}: API still failing after {attempts} attempt(s): {failure[:300]}")
