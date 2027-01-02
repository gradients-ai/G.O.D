"""loki-gateway's .htpasswd: written before the gateway starts, never left as a directory."""

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "ops/observability/write_loki_htpasswd.sh"
GATEWAY_COMPOSE_FILES = [
    ROOT / "ops/compose/docker-compose.observability.yml",
    ROOT / "ops/compose/docker-compose.observability-server.yml",
]

# Stands in for htpasswd: records the password it was given on stdin, prints a bcrypt-shaped entry.
FAKE_HTPASSWD = """#!/usr/bin/env bash
set -e
user="${@: -1}"
cat > "$FAKE_HTPASSWD_STDIN"
printf '%s:$2y$05$fakehashfakehashfakehash\\n\\n' "$user"
"""


@pytest.fixture
def env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "htpasswd"
    fake.write_text(FAKE_HTPASSWD)
    fake.chmod(0o755)
    out_dir = tmp_path / "nginx"
    out_dir.mkdir()
    environ = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "LOKI_HTPASSWD_DIR": str(out_dir),
        "FAKE_HTPASSWD_STDIN": str(tmp_path / "stdin"),
    }
    return tmp_path, out_dir, environ


def run(environ, env_file):
    return subprocess.run(["bash", str(SCRIPT), str(env_file)], env=environ, capture_output=True, text=True)


def test_writes_a_file_from_the_env_file_with_the_password_on_stdin_only(env):
    tmp, out_dir, environ = env
    env_file = tmp / ".vali.env"
    env_file.write_text('FOO=1\nLOKI_PASSWORD="s3cret-pass-value"\n')
    res = run(environ, env_file)
    assert res.returncode == 0, res.stderr
    out = out_dir / ".htpasswd"
    assert out.is_file()
    assert out.read_text().startswith("trainer:$2y$")
    assert stat.S_IMODE(out.stat().st_mode) == 0o644
    assert (tmp / "stdin").read_text() == "s3cret-pass-value"
    assert "s3cret-pass-value" not in res.stdout + res.stderr


def test_uses_loki_username(env):
    tmp, out_dir, environ = env
    env_file = tmp / ".vali.env"
    env_file.write_text("LOKI_USERNAME=shipper\nLOKI_PASSWORD=abc123abc123\n")
    assert run(environ, env_file).returncode == 0
    assert (out_dir / ".htpasswd").read_text().startswith("shipper:")


def test_replaces_the_empty_directory_docker_leaves_behind(env):
    tmp, out_dir, environ = env
    (out_dir / ".htpasswd").mkdir()
    env_file = tmp / ".vali.env"
    env_file.write_text("LOKI_PASSWORD=abc123abc123\n")
    res = run(environ, env_file)
    assert res.returncode == 0, res.stderr
    assert (out_dir / ".htpasswd").is_file()


def test_refuses_a_directory_with_contents(env):
    tmp, out_dir, environ = env
    (out_dir / ".htpasswd").mkdir()
    (out_dir / ".htpasswd" / "x").write_text("x")
    env_file = tmp / ".vali.env"
    env_file.write_text("LOKI_PASSWORD=abc123abc123\n")
    res = run(environ, env_file)
    assert res.returncode != 0
    assert "is a directory" in res.stderr


def test_without_a_password_it_locks_pushes_with_a_random_one(env):
    tmp, out_dir, environ = env
    env_file = tmp / ".vali.env"
    env_file.write_text("FOO=1\n")
    res = run(environ, env_file)
    assert res.returncode == 0, res.stderr
    assert "WARNING" in res.stderr
    assert (out_dir / ".htpasswd").is_file()
    assert len((tmp / "stdin").read_text()) >= 32


def test_missing_env_file_fails(env):
    tmp, _, environ = env
    assert run(environ, tmp / "nope.env").returncode != 0


@pytest.mark.parametrize("path", GATEWAY_COMPOSE_FILES, ids=lambda p: p.name)
def test_compose_never_creates_htpasswd_as_a_directory(path):
    gateway = yaml.safe_load(path.read_text())["services"]["loki-gateway"]
    mounts = [v for v in gateway["volumes"] if isinstance(v, dict) and v.get("target") == "/etc/nginx/.htpasswd"]
    assert len(mounts) == 1, "mount .htpasswd with the long syntax"
    assert mounts[0]["bind"]["create_host_path"] is False
    assert not any(isinstance(v, str) and ".htpasswd" in v for v in gateway["volumes"])


def test_every_task_that_starts_the_validator_stack_writes_htpasswd_first():
    tasks = yaml.safe_load((ROOT / "Taskfile.yml").read_text())["tasks"]
    for name, task in tasks.items():
        cmds = task.get("cmds", [])
        for i, cmd in enumerate(cmds):
            text = cmd if isinstance(cmd, str) else ""
            # `compose ... run <svc>` only starts that service's dependencies; `compose ... up` starts all of them.
            starts_gateway = (
                "docker compose" in text
                and " run " not in text
                and " up " in f"{text} "
                and ("ops/compose/docker-compose.yml" in text or "docker-compose.observability-server.yml" in text)
            )
            if starts_gateway:
                before = [c for c in cmds[:i] if isinstance(c, dict)]
                assert {"task": "loki-htpasswd"} in before, f"task {name} starts loki-gateway before writing .htpasswd"
