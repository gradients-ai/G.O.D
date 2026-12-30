import asyncio
from pathlib import Path

import pytest

from validator.infrastructure import claude_sandbox
from validator.infrastructure.claude_sandbox import ReviewQueryError
from validator.infrastructure.claude_sandbox import TransientReviewError
from validator.infrastructure.claude_sandbox import agent_env
from validator.infrastructure.claude_sandbox import confine_to_cwd_hooks
from validator.infrastructure.claude_sandbox import is_rejected_request_error
from validator.infrastructure.claude_sandbox import is_transient_api_error
from validator.infrastructure.claude_sandbox import llm_credentials_set
from validator.infrastructure.claude_sandbox import model_from_env
from validator.infrastructure.claude_sandbox import review_models
from validator.infrastructure.claude_sandbox import run_review_query
from validator.infrastructure.claude_sandbox import tool_call_denial


@pytest.fixture
def root(tmp_path: Path) -> Path:
    repo = tmp_path / "review"
    (repo / "challenger").mkdir(parents=True)
    (repo / "challenger" / "train.py").write_text("print(1)\n")
    (tmp_path / "secret.env").write_text("KEY=1\n")
    (repo / "challenger" / "link.env").symlink_to(tmp_path / "secret.env")
    (repo / "challenger" / "linkdir").symlink_to(tmp_path, target_is_directory=True)
    return repo.resolve()


@pytest.mark.parametrize(
    "tool,tool_input",
    [
        ("Read", {"file_path": "challenger/train.py"}),
        ("Read", {"file_path": "{root}/challenger/train.py"}),
        ("Glob", {"pattern": "**/*.py"}),
        ("Glob", {"pattern": "*.py", "path": "challenger"}),
        ("Grep", {"pattern": "import os", "path": "{root}", "glob": "*.py"}),
        ("Grep", {"pattern": "../../etc/passwd"}),
    ],
)
def test_calls_inside_the_repo_are_allowed(root, tool, tool_input):
    tool_input = {k: v.format(root=root) for k, v in tool_input.items()}
    assert tool_call_denial(root, tool, tool_input) is None


@pytest.mark.parametrize(
    "tool,tool_input",
    [
        ("Read", {"file_path": "/etc/passwd"}),
        ("Read", {"file_path": "../secret.env"}),
        ("Read", {"file_path": "~/.ssh/id_rsa"}),
        ("Read", {"file_path": "challenger/link.env"}),
        ("Read", {"file_path": "challenger/linkdir/secret.env"}),
        ("Glob", {"pattern": "*", "path": ".."}),
        ("Glob", {"pattern": "/root/**"}),
        ("Glob", {"pattern": "../*.env"}),
        ("Grep", {"pattern": "KEY", "path": "/"}),
        ("Grep", {"pattern": "KEY", "glob": "../**"}),
        ("Bash", {"command": "cat /etc/passwd"}),
        ("WebFetch", {"url": "https://example.com"}),
    ],
)
def test_calls_reaching_outside_are_denied(root, tool, tool_input):
    assert tool_call_denial(root, tool, tool_input)


def test_hook_returns_a_deny_decision(root):
    pytest.importorskip("claude_agent_sdk")
    [matcher] = confine_to_cwd_hooks(root)["PreToolUse"]
    [hook] = matcher.hooks

    denied = asyncio.run(hook({"tool_name": "Read", "tool_input": {"file_path": "/etc/passwd"}}, None, {}))
    allowed = asyncio.run(hook({"tool_name": "Read", "tool_input": {"file_path": "challenger/train.py"}}, None, {}))

    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert allowed == {}


def test_agent_env_keeps_only_what_the_cli_needs():
    env = agent_env(
        {
            "PATH": "/bin",
            "HOME": "/home/v",
            "ANTHROPIC_API_KEY": "sk-ant",
            "FRONTEND_API_KEY": "f",
            "ADMIN_API_KEY": "a",
            "POSTGRES_PASSWORD": "p",
            "S3_COMPATIBLE_SECRET_KEY": "s",
            "PWD": "/x",
        }
    )
    assert env["PATH"] == "/bin" and env["HOME"] == "/home/v" and env["ANTHROPIC_API_KEY"] == "sk-ant"
    for secret in ("FRONTEND_API_KEY", "ADMIN_API_KEY", "POSTGRES_PASSWORD", "S3_COMPATIBLE_SECRET_KEY"):
        assert env[secret] == ""
    assert "PWD" not in env


def test_agent_env_maps_llm_settings_to_cli_names():
    env = agent_env(
        {"LLM_API_URL": "https://llm.example", "LLM_API_KEY": "k", "LLM_SMALL_MODEL": "small", "ANTHROPIC_API_KEY": "old"}
    )
    assert env["ANTHROPIC_BASE_URL"] == "https://llm.example" and env["ANTHROPIC_API_KEY"] == "k"
    assert env["ANTHROPIC_SMALL_FAST_MODEL"] == "small" and env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "small"
    assert env["LLM_API_KEY"] == ""


def test_agent_env_never_sends_anthropic_key_to_another_provider():
    env = agent_env({"LLM_API_URL": "https://llm.example", "ANTHROPIC_API_KEY": "old"})
    assert env["ANTHROPIC_API_KEY"] == ""
    assert not llm_credentials_set({"LLM_API_URL": "https://llm.example", "ANTHROPIC_API_KEY": "old"})


def test_agent_env_keeps_anthropic_fallback():
    env = agent_env({"ANTHROPIC_API_KEY": "old"})
    assert env["ANTHROPIC_API_KEY"] == "old"
    assert llm_credentials_set({"ANTHROPIC_API_KEY": "old"})
    assert not llm_credentials_set({"ANTHROPIC_API_KEY": "", "LLM_API_KEY": ""})


def test_model_from_env_reads_override_per_call(monkeypatch):
    monkeypatch.delenv("LLM_REVIEW_MODEL", raising=False)
    assert model_from_env("LLM_REVIEW_MODEL", "claude-opus-4-8") == "claude-opus-4-8"
    monkeypatch.setenv("LLM_REVIEW_MODEL", "")
    assert model_from_env("LLM_REVIEW_MODEL", "claude-opus-4-8") == "claude-opus-4-8"
    monkeypatch.setenv("LLM_REVIEW_MODEL", "claude-opus-5-5")
    assert model_from_env("LLM_REVIEW_MODEL", "claude-opus-4-8") == "claude-opus-5-5"


def test_llm_credentials_set_reads_process_env(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_URL", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "k")
    assert llm_credentials_set()


def test_agent_env_ignores_blank_llm_settings():
    env = agent_env({"LLM_API_URL": " ", "LLM_API_KEY": "", "ANTHROPIC_API_KEY": "old"})
    assert env["ANTHROPIC_API_KEY"] == "old" and "ANTHROPIC_BASE_URL" not in env
    assert llm_credentials_set({"LLM_API_URL": " ", "ANTHROPIC_API_KEY": "old"})


def test_llm_api_key_alone_replaces_anthropic_key():
    assert agent_env({"LLM_API_KEY": "new", "ANTHROPIC_API_KEY": "old"})["ANTHROPIC_API_KEY"] == "new"


class _Result:
    def __init__(self, result: str, is_error: bool = False):
        self.result = result
        self.is_error = is_error


def _scripted_query(outcomes: list):
    """Each call replays one outcome: a _Result, or (a _Result or None, an exception raised after it)."""
    calls = {"n": 0}

    async def query(prompt, options):
        outcome = outcomes[calls["n"]]
        calls["n"] += 1
        message, exc = outcome if isinstance(outcome, tuple) else (outcome, None)
        if message is not None:
            yield message
        if exc is not None:
            raise exc

    return query, calls


_ROUTING_503 = (
    "API Error: 503 routing_unavailable: The service is unable to route claude-opus-4-8 right now. Please retry shortly."
)
# The text the SDK's ProcessError carries when the CLI exits after an API error.
_CLI_EXIT = RuntimeError("Command failed with exit code 1 (exit code: 1)\nError output: Check stderr output for details")
_PROD_503 = (_Result(_ROUTING_503, is_error=True), _CLI_EXIT)


@pytest.fixture(autouse=True)
def _no_outage_and_no_sleep(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(claude_sandbox, "_outage_until", 0.0)
    monkeypatch.setattr(claude_sandbox, "_unserved_models", {})
    monkeypatch.setattr(claude_sandbox.asyncio, "sleep", fake_sleep)
    return sleeps


def _run(query, **kwargs):
    return asyncio.run(run_review_query(query, _Result, "p", None, label="test", **kwargs))


def test_run_review_query_retries_prod_503_with_default_backoff(_no_outage_and_no_sleep):
    query, calls = _scripted_query([_PROD_503, _PROD_503, _Result('{"ok": 1}')])
    assert _run(query) == '{"ok": 1}'
    assert calls["n"] == 3
    assert len(_no_outage_and_no_sleep) == 2
    for slept, base in zip(_no_outage_and_no_sleep, claude_sandbox.TRANSIENT_RETRY_DELAYS_S):
        assert 0.8 * base <= slept <= 1.2 * base


def test_run_review_query_retries_transient_error_without_exit_failure():
    query, calls = _scripted_query([_Result("API Error: 529 overloaded_error", is_error=True), _Result("done")])
    assert _run(query) == "done"
    assert calls["n"] == 2


def test_run_review_query_gives_up_then_later_queries_try_once():
    query, calls = _scripted_query([_PROD_503] * 5)
    with pytest.raises(TransientReviewError):
        _run(query)
    assert calls["n"] == 5

    query, calls = _scripted_query([_PROD_503, _Result("never reached")])
    with pytest.raises(TransientReviewError):
        _run(query)
    assert calls["n"] == 1


def test_run_review_query_does_not_retry_other_errors():
    query, calls = _scripted_query([(_Result("API Error: 401 invalid x-api-key", is_error=True), _CLI_EXIT)])
    with pytest.raises(RuntimeError, match="exit code 1"):
        _run(query)
    assert calls["n"] == 1

    query, calls = _scripted_query([_Result("Reached max budget", is_error=True)])
    assert _run(query) == "Reached max budget"
    assert calls["n"] == 1

    query, calls = _scripted_query([(None, _CLI_EXIT)])
    with pytest.raises(RuntimeError, match="exit code 1"):
        _run(query)
    assert calls["n"] == 1

    query, calls = _scripted_query([(_Result("verdict"), _CLI_EXIT)])
    with pytest.raises(RuntimeError, match="exit code 1"):
        _run(query)
    assert calls["n"] == 1


@pytest.mark.parametrize(
    "text,expected",
    [
        (_ROUTING_503, True),
        ('API Error: 529 {"type":"overloaded_error"}', True),
        ("API Error: 429 rate_limit_error", True),
        ("API Error: Repeated 529 Overloaded errors", True),
        ("API Error: Overloaded", True),
        ("API Error: Request timed out.", True),
        ("API Error: 401 invalid key", False),
        ("API Error: 400 input length and max_tokens exceed context limit: 199500 + 512 > 200000", False),
        ("the loss went from 500 to 503 steps", False),
        ("", False),
    ],
)
def test_is_transient_api_error(text: str, expected: bool):
    assert is_transient_api_error(text) is expected


def test_success_closes_the_outage_window():
    claude_sandbox._outage_until = claude_sandbox.time.monotonic() + 600
    query, _ = _scripted_query([_Result("ok")])
    assert _run(query) == "ok"
    query, calls = _scripted_query([_PROD_503, _Result("ok again")])
    assert _run(query) == "ok again"
    assert calls["n"] == 2


class _Options:
    def __init__(self, model: str):
        self.model = model


def _model_query(outcomes_by_model: dict[str, list]):
    """Replays the next outcome for whichever model the options name; records the models called, in order."""
    seen: list[str] = []

    async def query(prompt, options):
        seen.append(options.model)
        outcome = outcomes_by_model[options.model].pop(0)
        message, exc = outcome if isinstance(outcome, tuple) else (outcome, None)
        if message is not None:
            yield message
        if exc is not None:
            raise exc

    return query, seen


_CHAIN = ["claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7"]


def _run_chain(query, models=_CHAIN, **kwargs):
    return asyncio.run(run_review_query(query, _Result, "p", _Options(models[0]), label="test", models=models, **kwargs))


def test_503_on_one_model_moves_to_the_next_at_once(_no_outage_and_no_sleep):
    query, seen = _model_query({"claude-opus-5-5": [_PROD_503], "claude-opus-5": [_Result("verdict")]})
    assert _run_chain(query) == "verdict"
    assert seen == ["claude-opus-5-5", "claude-opus-5"]
    assert _no_outage_and_no_sleep == []


def test_backoff_only_after_every_model_failed(_no_outage_and_no_sleep):
    query, seen = _model_query({m: [_PROD_503] for m in _CHAIN[1:]} | {_CHAIN[0]: [_PROD_503, _Result("ok")]})
    assert _run_chain(query) == "ok"
    assert seen == [*_CHAIN, _CHAIN[0]]
    assert len(_no_outage_and_no_sleep) == 1
    base = claude_sandbox.TRANSIENT_RETRY_DELAYS_S[0]
    assert 0.8 * base <= _no_outage_and_no_sleep[0] <= 1.2 * base


def test_chain_gets_every_pass_then_outage_gets_one_pass(_no_outage_and_no_sleep):
    passes = len(claude_sandbox.TRANSIENT_RETRY_DELAYS_S) + 1
    query, seen = _model_query({m: [_PROD_503] * passes for m in _CHAIN})
    with pytest.raises(TransientReviewError):
        _run_chain(query)
    assert seen == _CHAIN * passes
    assert len(_no_outage_and_no_sleep) == passes - 1

    query, seen = _model_query({m: [_PROD_503] for m in _CHAIN})
    with pytest.raises(TransientReviewError):
        _run_chain(query)
    assert seen == _CHAIN


def test_outage_window_still_falls_back(_no_outage_and_no_sleep):
    claude_sandbox._outage_until = claude_sandbox.time.monotonic() + 600
    query, seen = _model_query({"claude-opus-5-5": [_PROD_503], "claude-opus-5": [_Result("ok")]})
    assert _run_chain(query) == "ok"
    assert seen == ["claude-opus-5-5", "claude-opus-5"]
    assert _no_outage_and_no_sleep == []
    assert claude_sandbox._outage_until == 0.0


def _not_found(model: str):
    return (_Result(f"API Error: 404 not_found_error: model: {model}", is_error=True), _CLI_EXIT)


def test_model_the_provider_does_not_serve_is_skipped_and_remembered():
    query, seen = _model_query(
        {
            "claude-opus-5-5": [_PROD_503, _Result("second")],
            "claude-opus-5": [_not_found("claude-opus-5")],
            "claude-opus-4-8": [_Result("ok")],
        }
    )
    assert _run_chain(query) == "ok"
    assert seen == ["claude-opus-5-5", "claude-opus-5", "claude-opus-4-8"]
    assert _run_chain(query) == "second"
    assert "claude-opus-5" not in seen[3:]


def test_unknown_primary_is_skipped_when_fallbacks_exist():
    query, seen = _model_query({"claude-opus-5-5": [_not_found("claude-opus-5-5")], "claude-opus-5": [_Result("ok")]})
    assert _run_chain(query) == "ok"
    assert seen == ["claude-opus-5-5", "claude-opus-5"]


def test_unknown_model_alone_still_raises():
    query, seen = _model_query({"claude-opus-5-5": [_not_found("claude-opus-5-5")]})
    with pytest.raises(RuntimeError, match="exit code 1"):
        _run_chain(query, models=["claude-opus-5-5"])
    assert seen == ["claude-opus-5-5"]


def test_every_fallback_unserved_degrades_to_primary_retries(_no_outage_and_no_sleep):
    query, seen = _model_query(
        {
            "claude-opus-5-5": [_PROD_503, _Result("ok")],
            **{m: [_not_found(m)] for m in _CHAIN[1:]},
        }
    )
    assert _run_chain(query) == "ok"
    assert seen == [*_CHAIN, "claude-opus-5-5"]
    assert len(_no_outage_and_no_sleep) == 1


def test_404_that_does_not_name_a_model_is_not_a_skip():
    other_404 = (_Result("API Error: 404 page not found", is_error=True), _CLI_EXIT)
    query, seen = _model_query({"claude-opus-5-5": [_PROD_503], "claude-opus-5": [other_404]})
    with pytest.raises(RuntimeError, match="exit code 1"):
        _run_chain(query)
    assert seen == ["claude-opus-5-5", "claude-opus-5"]


def test_non_transient_error_on_a_fallback_is_not_retried():
    query, seen = _model_query({"claude-opus-5-5": [_PROD_503], "claude-opus-5": [_Result("Reached max budget", is_error=True)]})
    assert _run_chain(query) == "Reached max budget"
    assert seen == ["claude-opus-5-5", "claude-opus-5"]


def test_with_model_copies_real_agent_options():
    sdk = pytest.importorskip("claude_agent_sdk")
    hooks = {"PreToolUse": []}
    options = sdk.ClaudeAgentOptions(model="claude-opus-5-5", env={"A": "1"}, hooks=hooks, max_turns=60)
    copy = claude_sandbox._with_model(options, "claude-opus-5")
    assert copy.model == "claude-opus-5" and options.model == "claude-opus-5-5"
    assert copy.env == {"A": "1"} and copy.hooks is hooks and copy.max_turns == 60


def test_review_models_order_and_overrides(monkeypatch):
    defaults = ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8")
    monkeypatch.delenv("LLM_REVIEW_MODEL", raising=False)
    monkeypatch.delenv("LLM_REVIEW_FALLBACK_MODELS", raising=False)
    assert review_models("LLM_REVIEW_MODEL", "claude-opus-5-5", "LLM_REVIEW_FALLBACK_MODELS", defaults) == list(defaults)

    monkeypatch.setenv("LLM_REVIEW_MODEL", "claude-opus-4-8")
    assert review_models("LLM_REVIEW_MODEL", "claude-opus-5-5", "LLM_REVIEW_FALLBACK_MODELS", defaults) == [
        "claude-opus-4-8",
        "claude-opus-5-5",
        "claude-opus-5",
    ]

    monkeypatch.setenv("LLM_REVIEW_FALLBACK_MODELS", " a , ,b,a")
    assert review_models("LLM_REVIEW_MODEL", "x", "LLM_REVIEW_FALLBACK_MODELS", defaults) == ["claude-opus-4-8", "a", "b"]

    monkeypatch.setenv("LLM_REVIEW_FALLBACK_MODELS", "none")
    assert review_models("LLM_REVIEW_MODEL", "x", "LLM_REVIEW_FALLBACK_MODELS", defaults) == ["claude-opus-4-8"]


def test_no_new_pass_after_the_retry_deadline(monkeypatch, _no_outage_and_no_sleep):
    clock = {"t": 1000.0}
    monkeypatch.setattr(claude_sandbox.time, "monotonic", lambda: clock["t"])

    def slow_503():
        clock["t"] += 400  # each attempt fails ~7 min in
        return _PROD_503

    calls: list[str] = []

    async def query(prompt, options):
        calls.append(options.model)
        message, exc = slow_503()
        yield message
        raise exc

    with pytest.raises(TransientReviewError):
        _run_chain(query, models=_CHAIN[:2])
    assert len(calls) == 4  # two passes: 1600 s > the 1200 s deadline before the third
    assert len(_no_outage_and_no_sleep) == 1


def test_unserved_model_is_tried_again_after_its_ttl(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(claude_sandbox.time, "monotonic", lambda: clock["t"])
    query, seen = _model_query(
        {"claude-opus-5-5": [_not_found("claude-opus-5-5"), _Result("back")], "claude-opus-5": [_Result("a"), _Result("b")]}
    )
    assert _run_chain(query, models=_CHAIN[:2]) == "a"
    assert _run_chain(query, models=_CHAIN[:2]) == "b"
    clock["t"] += claude_sandbox.UNSERVED_MODEL_TTL_S + 1
    assert _run_chain(query, models=_CHAIN[:2]) == "back"
    assert seen == ["claude-opus-5-5", "claude-opus-5", "claude-opus-5", "claude-opus-5-5"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("API Error: 404 not_found_error: model: claude-opus-5", True),
        ('API Error: 404 {"type":"error","error":{"type":"not_found_error","message":"model: x"}}', True),
        ("The model could not complete: file not found", False),
        ("API Error: 404 page not found", False),
    ],
)
def test_is_unknown_model_error(text: str, expected: bool):
    assert claude_sandbox.is_unknown_model_error(text) is expected


# What the proxy answered on 28 Dec for every claude-opus-5-5 query from the pinned CLI (other models worked).
_REJECTED_400 = (
    'API Error: 400 {"type":"error","error":{"type":"invalid_request_error",'
    '"message":"The upstream provider rejected the request as invalid"},"request_id":"01MAYHFGY9HPS38GAC3T8FWGRN"}'
)
_PROD_400 = (_Result(_REJECTED_400, is_error=True), _CLI_EXIT)


@pytest.mark.parametrize(
    "text,expected",
    [
        (_REJECTED_400, True),
        ("API Error: 400 input length and max_tokens exceed context limit", False),
        ("API Error: 400 credit balance is too low", False),
        ("API Error: 401 invalid key", False),
        ("API Error: 4000 tokens", False),
        ("", False),
    ],
)
def test_is_rejected_request_error(text: str, expected: bool):
    assert is_rejected_request_error(text) is expected


def test_rejected_request_moves_to_the_next_model_without_waiting(_no_outage_and_no_sleep):
    query, seen = _model_query({"claude-opus-5-5": [_PROD_400, _Result("second")], "claude-opus-5": [_Result("ok")]})
    assert _run_chain(query) == "ok"
    assert seen == ["claude-opus-5-5", "claude-opus-5"]
    assert _no_outage_and_no_sleep == []
    # Not remembered: the next query tries the primary again.
    assert _run_chain(query) == "second"
    assert claude_sandbox._unserved_models == {}


def test_rejected_request_on_the_last_model_raises_with_the_api_error():
    query, seen = _model_query({"claude-opus-5-5": [_PROD_400]})
    with pytest.raises(ReviewQueryError) as raised:
        _run_chain(query, models=["claude-opus-5-5"])
    message = str(raised.value)
    assert "model claude-opus-5-5" in message
    assert "upstream provider rejected the request" in message
    assert "exit code 1" in message
    assert seen == ["claude-opus-5-5"]


class _StderrOptions:
    def __init__(self, model: str):
        self.model = model
        self.stderr = None


def test_failed_query_error_carries_the_cli_stderr_tail():
    async def query(prompt, options):
        assert options.stderr is not None
        options.stderr("starting")
        options.stderr("fatal: proxy said no")
        if False:
            yield None
        raise _CLI_EXIT

    options = _StderrOptions("claude-opus-5")
    with pytest.raises(ReviewQueryError, match="stderr: starting \\| fatal: proxy said no"):
        asyncio.run(run_review_query(query, _Result, "p", options, label="test"))
    assert options.stderr is None


def test_stderr_callback_is_set_on_real_agent_options():
    sdk = pytest.importorskip("claude_agent_sdk")
    lines: list[str] = []
    options = sdk.ClaudeAgentOptions(model="claude-opus-5")
    copy = claude_sandbox._with_stderr(options, lines.append)
    assert copy.stderr is not None and options.stderr is None
    copy.stderr("x")
    assert lines == ["x"]


def test_rejected_request_on_every_model_tries_each_once_then_raises(_no_outage_and_no_sleep):
    query, seen = _model_query({model: [_PROD_400] for model in _CHAIN})
    with pytest.raises(ReviewQueryError) as raised:
        _run_chain(query)
    assert seen == list(_CHAIN)
    assert not isinstance(raised.value, claude_sandbox.TransientReviewError)
    assert _no_outage_and_no_sleep == []


def test_other_400_is_not_skipped_to_the_next_model():
    too_long = (_Result("API Error: 400 input length and max_tokens exceed context limit", is_error=True), _CLI_EXIT)
    query, seen = _model_query({"claude-opus-5-5": [too_long], "claude-opus-5": [_Result("ok")]})
    with pytest.raises(ReviewQueryError):
        _run_chain(query)
    assert seen == ["claude-opus-5-5"]


def test_rejected_request_on_the_last_model_without_a_cli_exit_is_not_a_verdict():
    query, seen = _model_query({"claude-opus-5-5": [_Result(_REJECTED_400, is_error=True)]})
    with pytest.raises(ReviewQueryError) as raised:
        _run_chain(query, models=["claude-opus-5-5"])
    assert "upstream provider rejected" in str(raised.value)


def test_unserved_model_on_the_last_model_without_a_cli_exit_is_not_a_verdict():
    query, seen = _model_query(
        {"claude-opus-5-5": [_Result("API Error: 404 not_found_error: model: claude-opus-5-5", is_error=True)]}
    )
    with pytest.raises(ReviewQueryError) as raised:
        _run_chain(query, models=["claude-opus-5-5"])
    assert "404" in str(raised.value)
    assert seen == ["claude-opus-5-5"]
