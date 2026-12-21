import asyncio
from pathlib import Path

import pytest

from validator.infrastructure.claude_sandbox import TransientReviewError
from validator.infrastructure.claude_sandbox import agent_env
from validator.infrastructure.claude_sandbox import confine_to_cwd_hooks
from validator.infrastructure.claude_sandbox import is_transient_api_error
from validator.infrastructure.claude_sandbox import llm_credentials_set
from validator.infrastructure.claude_sandbox import model_from_env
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
    """Each call replays one outcome: a _Result, or (a _Result, an exception raised after it)."""
    calls = {"n": 0}

    async def query(prompt, options):
        outcome = outcomes[calls["n"]]
        calls["n"] += 1
        message, exc = outcome if isinstance(outcome, tuple) else (outcome, None)
        yield message
        if exc is not None:
            raise exc

    return query, calls


_ROUTING_503 = "API Error: 503 routing_unavailable: The service is unable to route claude-opus-4-8 right now."


def _run(query, delays=(0.0, 0.0)):
    return asyncio.run(run_review_query(query, _Result, "p", None, label="test", delays_s=delays))


def test_run_review_query_retries_transient_error_then_succeeds():
    query, calls = _scripted_query(
        [(_Result(_ROUTING_503, is_error=True), RuntimeError("Command failed with exit code 1")), _Result('{"ok": 1}')]
    )
    assert _run(query) == '{"ok": 1}'
    assert calls["n"] == 2


def test_run_review_query_retries_transient_error_without_exit_failure():
    query, calls = _scripted_query([_Result("API Error: 529 overloaded_error", is_error=True), _Result("done")])
    assert _run(query) == "done"
    assert calls["n"] == 2


def test_run_review_query_gives_up_after_all_delays():
    failing = (_Result(_ROUTING_503, is_error=True), RuntimeError("Command failed with exit code 1"))
    query, calls = _scripted_query([failing, failing, failing])
    with pytest.raises(TransientReviewError):
        _run(query)
    assert calls["n"] == 3


def test_run_review_query_does_not_retry_other_errors():
    query, calls = _scripted_query([(_Result("API Error: 401 invalid x-api-key", is_error=True), RuntimeError("exit 1"))])
    with pytest.raises(RuntimeError, match="exit 1"):
        _run(query)
    assert calls["n"] == 1

    query, calls = _scripted_query([_Result("Reached max budget", is_error=True)])
    assert _run(query) == "Reached max budget"
    assert calls["n"] == 1


@pytest.mark.parametrize(
    "text,expected",
    [
        (_ROUTING_503, True),
        ("API Error: 529 overloaded_error", True),
        ("429 rate_limit_error", True),
        ("401 invalid key", False),
        ("", False),
    ],
)
def test_is_transient_api_error(text: str, expected: bool):
    assert is_transient_api_error(text) is expected
