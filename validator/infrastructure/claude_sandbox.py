"""Limits for the read-only Claude agents that review miner repositories.

The agents run the Claude Code CLI with Read/Glob/Grep over a checkout. Two limits apply on top of the tool allowlist:

- `agent_env()`: the CLI process sees only the variables it needs. The SDK merges `ClaudeAgentOptions.env` over the
  validator's own environment, so every other variable is overridden with an empty value.
- `confine_to_cwd_hooks(cwd)`: a PreToolUse hook that denies any tool call whose path resolves (after `~`, `..` and
  symlinks) outside the agent's working directory, and any tool other than Read, Glob and Grep. Hooks run for every
  tool call, including tools already allowed by `allowed_tools`.

`run_review_query(...)` runs one agent query and retries it with backoff when the API answers with a transient error
(503 routing_unavailable, 529 overloaded, 429, 5xx), so a few minutes of provider trouble do not fail a review. After
one query runs out of retries, the others in the outage window try once only.
"""

import asyncio
import os
import random
import re
import time
from collections.abc import AsyncIterator
from collections.abc import Callable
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


# Backoff (seconds) between attempts when the API returns a transient error: five attempts over ~7.5 minutes.
TRANSIENT_RETRY_DELAYS_S = (30.0, 60.0, 120.0, 240.0)
# After one query has used up every retry, queries started within this window try once only, so a long outage costs
# one backoff in total, not one per pair or per entrant.
OUTAGE_WINDOW_S = 600.0
_TRANSIENT_API_ERROR = re.compile(
    r"API Error: (?:Repeated )?(?:429|5\d\d)\b"
    r"|API Error:[^\n]*?(?:overloaded|request timed out)"
    r"|routing_unavailable|overloaded_error",
    re.IGNORECASE,
)
_outage_until = 0.0


class TransientReviewError(RuntimeError):
    """The API kept returning a transient error after every retry."""


def is_transient_api_error(text: str) -> bool:
    return bool(_TRANSIENT_API_ERROR.search(text or ""))


async def _query_once(
    query: Callable[..., AsyncIterator[Any]], result_message_cls: type, prompt: str, options: Any, label: str
) -> tuple[str, str | None]:
    """Final result text, and the transient error text when the API answered with one (an exception the CLI raises
    after that error is dropped; any other exception propagates)."""
    result_text = ""
    error_text: str | None = None
    try:
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, result_message_cls):
                result_text = message.result or ""
                if message.is_error:
                    error_text = result_text
                    logger.warning(f"{label}: Claude returned an error: {result_text[:300]}")
    except Exception:
        if error_text is None or not is_transient_api_error(error_text):
            raise
    if error_text is not None and is_transient_api_error(error_text):
        return result_text, error_text
    return result_text, None


async def run_review_query(
    query: Callable[..., AsyncIterator[Any]],
    result_message_cls: type,
    prompt: str,
    options: Any,
    label: str,
    delays_s: tuple[float, ...] = TRANSIENT_RETRY_DELAYS_S,
) -> str:
    """Run one agent query and return the final result text.

    On a transient API error (the result message has `is_error` with `API Error: 429/5xx`, `routing_unavailable` or
    `overloaded_error`, after which the CLI usually exits non-zero) the query is retried after each delay in
    `delays_s`, with +-20% jitter, then `TransientReviewError` is raised. During an outage window opened by an earlier
    query that ran out of retries, there is a single attempt. Any other error behaves as before: an error result is
    returned as text, an exception is raised.
    """
    global _outage_until
    delays = () if time.monotonic() < _outage_until else delays_s
    attempt = 0
    while True:
        result_text, failure = await _query_once(query, result_message_cls, prompt, options, label)
        if failure is None:
            _outage_until = 0.0
            return result_text
        if attempt == len(delays):
            _outage_until = time.monotonic() + OUTAGE_WINDOW_S
            raise TransientReviewError(f"{label}: API still failing after {attempt + 1} attempt(s): {failure[:300]}")
        delay = delays[attempt] * random.uniform(0.8, 1.2)
        attempt += 1
        logger.warning(f"{label}: transient API error (attempt {attempt}); retrying in {delay:.0f}s")
        await asyncio.sleep(delay)
