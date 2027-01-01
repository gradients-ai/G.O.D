import hashlib
import os
import tempfile
from typing import Optional

import aiohttp
from git import Repo
from git.exc import GitCommandError

from core.git import GIT_ALLOWED_PROTOCOL_ENV
from core.git import build_authenticated_git_url
from core.git import sanitize_git_text
from core.logging import get_logger
from validator.app.config import Config


logger = get_logger(__name__)

# GitHub refuses a push over 2 GB. A batched upload (clone_and_push_repository(batched_dirs=...)) keeps the files it adds
# per push under this (their size on disk: git compresses, so the pack is smaller).
MAX_BATCH_PUSH_BYTES = 1536 * 1024 * 1024
PUBLISHED_BRANCH = "main"  # the branch a re-uploaded repo is pushed to


async def create_github_repository(name: str, description: str, token: str, username: str) -> dict:
    """Create a new repository on GitHub."""
    url = f"https://api.github.com/orgs/{username}/repos"

    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "GOD-Tournament-Winner-Reuploader",
    }
    data = {"name": name, "description": description, "auto_init": False}

    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=data, headers=headers) as response:
            if response.status == 201:
                return await response.json()
            else:
                error_text = await response.text()
                raise Exception(f"Failed to create repository: {response.status} - {error_text}")


async def repository_exists(name: str, token: str, username: str) -> bool:
    """Check if a repository exists."""
    url = f"https://api.github.com/repos/{username}/{name}"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "GOD-Tournament-Winner-Reuploader",
    }

    async with aiohttp.ClientSession() as session:
        async with session.get(url, headers=headers) as response:
            return response.status == 200


async def update_repository_description(name: str, description: str, token: str, username: str) -> bool:
    url = f"https://api.github.com/repos/{username}/{name}"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "GOD-Tournament-Winner-Reuploader",
    }
    data = {"description": description}

    async with aiohttp.ClientSession() as session:
        async with session.patch(url, json=data, headers=headers) as response:
            if response.status == 200:
                logger.info(f"Successfully updated description for repository {name}")
                return True
            else:
                error_text = await response.text()
                logger.error(f"Failed to update repository description: {response.status} - {error_text}")
                return False


def batch_files(root: str, dirs: tuple[str, ...], max_bytes: int = MAX_BATCH_PUSH_BYTES) -> list[list[str]]:
    """The files under dirs (repo-relative, sorted), in batches of at most max_bytes on disk; a file over max_bytes is a
    batch of its own."""
    files = []
    for folder in dirs:
        base = os.path.join(root, folder)
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames.sort()
            for name in sorted(filenames):
                path = os.path.join(dirpath, name)
                files.append((os.path.relpath(path, root), os.lstat(path).st_size))
    batches: list[list[str]] = []
    size = 0
    for rel, file_size in files:
        if not batches or (size + file_size > max_bytes and batches[-1]):
            batches.append([])
            size = 0
        batches[-1].append(rel)
        size += file_size
    return [batch for batch in batches if batch]


def _push_in_batches(repo: Repo, commit_message: str, batched_dirs: tuple[str, ...], max_batch_bytes: int) -> int:
    """On the orphan branch: commit and force-push everything but batched_dirs, then each batch of their files in its own
    commit and push. Returns the number of pushes."""
    root = repo.working_tree_dir
    repo.git.rm("-r", "-q", "--cached", "--ignore-unmatch", "--", *batched_dirs)  # the index keeps every other file
    repo.git.commit("--allow-empty", "-m", commit_message)
    repo.git.push("origin", PUBLISHED_BRANCH, "--force")
    batches = batch_files(root, tuple(d for d in batched_dirs if os.path.isdir(os.path.join(root, d))), max_batch_bytes)
    for number, batch in enumerate(batches, 1):
        repo.git.add("-f", "--", *batch)  # tracked in the source commit, even if a .gitignore matches
        repo.git.commit("-m", f"{commit_message} - {', '.join(batched_dirs)} part {number} of {len(batches)}")
        repo.git.push("origin", PUBLISHED_BRANCH)
    return 1 + len(batches)


def clone_and_push_repository(
    repo_url: str,
    new_repo_url: str,
    github_token: str,
    commit_hash: Optional[str] = None,
    source_github_token: Optional[str] = None,
    batched_dirs: tuple[str, ...] = (),
    max_batch_bytes: int = MAX_BATCH_PUSH_BYTES,
) -> None:
    """Publish the repo at commit_hash as one orphan commit, force-pushed to new_repo_url. batched_dirs (the Cascade
    tournament's answers/, up to 2 GiB): the code is the first commit and push, then those directories' files follow in
    commits of at most max_batch_bytes, one push each, so no push passes GitHub's 2 GB limit. Default: one commit, one
    push, as the main tournaments have always done."""
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_clone_url = build_authenticated_git_url(repo_url, source_github_token)
            # GitPython passes "--" before the URL; only https remotes are allowed.
            repo = Repo.clone_from(source_clone_url, temp_dir, env=GIT_ALLOWED_PROTOCOL_ENV)
            repo.git.update_environment(**GIT_ALLOWED_PROTOCOL_ENV)

            if commit_hash:
                repo.git.fetch("--all")
                repo.git.checkout(commit_hash)

            for remote in repo.remotes:
                if remote.name == "origin":
                    repo.delete_remote("origin")

            if new_repo_url.startswith("https://github.com/"):
                org_repo = new_repo_url.replace("https://github.com/", "").replace(".git", "")
                new_repo_url_with_token = f"https://{github_token}@github.com/{org_repo}.git"
                logger.info(f"Using token-based URL for push: https://***@github.com/{org_repo}.git")
            else:
                new_repo_url_with_token = new_repo_url.replace("https://", f"https://{github_token}@")

            repo.create_remote("origin", new_repo_url_with_token)

            try:
                repo.git.branch("-D", PUBLISHED_BRANCH)
            except GitCommandError:
                pass
            except Exception as e:
                logger.error(f"Error deleting main branch: {e}. Will continue anyway.")

            repo.git.checkout("--orphan", PUBLISHED_BRANCH)

            commit_message = f"Tournament winner repository - Commit: {commit_hash[:8] if commit_hash else 'latest'}"
            if batched_dirs:
                repo.git.config("--local", "user.name", "GOD Tournament Bot")
                repo.git.config("--local", "user.email", "tournament@god.ai")
                pushes = _push_in_batches(repo, commit_message, batched_dirs, max_batch_bytes)
                logger.info(f"Pushed {new_repo_url} in {pushes} pushes ({', '.join(batched_dirs)} batched)")
            else:
                repo.git.add(".")

                repo.git.commit("-m", commit_message)

                repo.git.config("--local", "user.name", "GOD Tournament Bot")
                repo.git.config("--local", "user.email", "tournament@god.ai")

                repo.git.push("origin", PUBLISHED_BRANCH, "--force")

            logger.info(f"Successfully pushed to {new_repo_url} with only the specified commit")

    except GitCommandError as e:
        raise RuntimeError(f"Git operation failed: {sanitize_git_text(str(e), source_github_token, github_token)}")
    except Exception as e:
        raise RuntimeError(f"Unexpected error: {sanitize_git_text(str(e), source_github_token, github_token)}")


async def upload_tournament_participant_repository(
    tournament_id: str,
    tournament_type: str,
    participant_hotkey: str,
    training_repo: str,
    commit_hash: str,
    config: Config,
    position: Optional[int] = None,
    participant_github_token: Optional[str] = None,
    batched_dirs: tuple[str, ...] = (),
) -> Optional[str]:
    """Upload a tournament participant's repository to GitHub. batched_dirs: see clone_and_push_repository."""
    github_token = config.github_token
    github_username = config.github_username

    if not github_token:
        logger.warning("GitHub token not available, skipping repository upload")
        return None

    if not github_username:
        logger.warning("GitHub username not available, skipping repository upload")
        return None

    try:
        repo_name = f"god-{tournament_type}-{tournament_id}-position-{position}".replace("_", "-")
        description = (
            f"G.O.D {tournament_type.title()} Tournament Position {position} - "
            f"{tournament_id} - Participant: {participant_hotkey}"
        )

        logger.info(f"Processing tournament participant repository: {training_repo}")
        logger.info(f"Generated name: {repo_name}")

        if await repository_exists(repo_name, github_token, github_username):
            logger.info(f"Repository {repo_name} already exists, will force push to it...")
            new_repo_url = f"https://github.com/{github_username}/{repo_name}.git"
            await update_repository_description(repo_name, description, github_token, github_username)
        else:
            logger.info(f"Creating repository: {repo_name}")
            new_repo = await create_github_repository(repo_name, description, github_token, github_username)
            new_repo_url = new_repo["clone_url"]

        logger.info(f"Cloning and pushing {training_repo}...")
        clone_and_push_repository(
            training_repo,
            new_repo_url,
            github_token,
            commit_hash,
            source_github_token=participant_github_token,
            batched_dirs=batched_dirs,
        )

        logger.info(f"Successfully re-uploaded {training_repo} to {new_repo_url}")

        return new_repo_url

    except Exception as e:
        logger.error(f"Error uploading tournament participant repository {training_repo}: {e}")
        return None


async def upload_flagged_duplicate_repository(
    tournament_id: str,
    tournament_type: str,
    participant_hotkey: str,
    training_repo: str,
    commit_hash: Optional[str],
    config: Config,
    participant_github_token: Optional[str] = None,
) -> Optional[str]:
    """Re-upload a confirmed-duplicate repo to the public gradients-opensource org.

    Published for transparency so anyone can clone the offending code and re-run the
    de-duplication check themselves. Returns the public repo URL (or None on failure)."""
    github_token = config.github_token
    github_username = config.github_username
    if not github_token or not github_username:
        logger.warning("GitHub token/username not available, skipping duplicate repository upload")
        return None

    try:
        # Hash the full hotkey: GitHub names are case-insensitive but ss58 hotkeys aren't, so a
        # short prefix can collide and force-push over another miner's repo.
        short = participant_hotkey[:8].lower()
        digest = hashlib.sha256(participant_hotkey.encode()).hexdigest()[:16]
        repo_name = f"god-{tournament_type}-{tournament_id}-dedup-{short}-{digest}".replace("_", "-")
        description = (
            f"G.O.D {tournament_type.title()} Tournament {tournament_id} - "
            f"flagged duplicate submission (hotkey {participant_hotkey})"
        )

        if await repository_exists(repo_name, github_token, github_username):
            new_repo_url = f"https://github.com/{github_username}/{repo_name}.git"
            await update_repository_description(repo_name, description, github_token, github_username)
        else:
            new_repo = await create_github_repository(repo_name, description, github_token, github_username)
            new_repo_url = new_repo["clone_url"]

        clone_and_push_repository(
            training_repo,
            new_repo_url,
            github_token,
            commit_hash,
            source_github_token=participant_github_token,
        )
        logger.info(f"Published flagged duplicate {participant_hotkey} to {new_repo_url}")
        return new_repo_url
    except Exception as e:
        logger.error(f"Error publishing flagged duplicate repository for {participant_hotkey}: {e}")
        return None
