import argparse
import os
import subprocess
import time

from core.logging import get_logger


logger = get_logger(__name__)

UPDATE_STEPS = "./ops/validator_ops/autoupdate_validator_steps.sh"

# Paths that no validator process reads at runtime. A pull that only touches these updates the checkout without a restart.
NON_RUNTIME_DIRS = ("docs/", "tests/")
NON_RUNTIME_SUFFIXES = (".md",)


def should_update_local(local_commit: str, remote_commit: str) -> bool:
    return local_commit != remote_commit


def is_non_runtime_path(path: str) -> bool:
    return path.startswith(NON_RUNTIME_DIRS) or path.endswith(NON_RUNTIME_SUFFIXES)


def needs_restart(changed_paths: list[str] | None) -> bool:
    """Restart unless the diff is known, non-empty and touches only non-runtime paths."""
    if not changed_paths:
        return True
    return not all(is_non_runtime_path(path) for path in changed_paths)


def changed_paths_between(base_commit: str, head_commit: str, cwd: str | None = None) -> list[str] | None:
    """Paths changed between two commits, with renames split into delete + add. None if git cannot diff them."""
    result = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", base_commit, head_commit],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return [path for path in result.stdout.split("\0") if path]


def run_update_steps() -> None:
    os.system(UPDATE_STEPS)
    time.sleep(20)


def apply_update(restarted_commit: str, new_commit: str, cwd: str | None = None) -> str:
    """Restart for new_commit unless everything since restarted_commit is non-runtime. Returns the commit now running."""
    changed_paths = changed_paths_between(restarted_commit, new_commit, cwd)
    if not needs_restart(changed_paths):
        logger.info(
            f"Updated checkout to {new_commit[:12]} without a restart: only non-runtime files changed "
            f"since {restarted_commit[:12]}"
        )
        return restarted_commit
    run_update_steps()
    return new_commit


def run_auto_updater():
    while not os.path.exists(".vali.env"):
        time.sleep(10)

    launch_command = "task validator"
    os.system(launch_command)
    restarted_commit = subprocess.getoutput("git rev-parse HEAD")
    time.sleep(60)

    while True:
        current_branch = subprocess.getoutput("git rev-parse --abbrev-ref HEAD")
        local_commit = subprocess.getoutput("git rev-parse HEAD")
        os.system("git fetch")
        remote_commit = subprocess.getoutput(f"git rev-parse origin/{current_branch}")

        if should_update_local(local_commit, remote_commit):
            reset_cmd = f"git reset --hard {remote_commit}"
            process = subprocess.Popen(reset_cmd.split(), stdout=subprocess.PIPE)
            output, error = process.communicate()
            if not error:
                restarted_commit = apply_update(restarted_commit, remote_commit)

        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run auto updates for a validator")
    args = parser.parse_args()
    run_auto_updater()
