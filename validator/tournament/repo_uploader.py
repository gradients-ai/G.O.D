import asyncio
import hashlib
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


def _github_headers(token: str) -> dict:
    return {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "GOD-Tournament-Winner-Reuploader",
    }


def participant_repository_name(tournament_id: str, tournament_type: str, position: Optional[int]) -> str:
    return f"god-{tournament_type}-{tournament_id}-position-{position}".replace("_", "-")


def _participant_repository_description(
    tournament_id: str, tournament_type: str, participant_hotkey: str, position: Optional[int]
) -> str:
    return (
        f"G.O.D {tournament_type.title()} Tournament Position {position} - "
        f"{tournament_id} - Participant: {participant_hotkey}"
    )


async def create_github_repository(
    name: str, description: str, token: str, username: str, private: bool = False
) -> dict:
    """Create a new repository on GitHub."""
    url = f"https://api.github.com/orgs/{username}/repos"

    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "GOD-Tournament-Winner-Reuploader",
    }
    data = {"name": name, "description": description, "auto_init": False, "private": private}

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


class GitHubLookupError(RuntimeError):
    """A GitHub read failed for a reason other than "not found" (rate limit, auth, 5xx)."""


async def _github_get(url: str, token: str) -> Optional[dict]:
    """The JSON of a GitHub GET, None on 404; GitHubLookupError on any other failure."""
    async with aiohttp.ClientSession() as session:
        async with session.get(url, headers=_github_headers(token)) as response:
            if response.status == 200:
                return await response.json()
            if response.status == 404:
                return None
            raise GitHubLookupError(f"GET {url} returned {response.status}")


async def get_repository(name: str, token: str, username: str) -> Optional[dict]:
    """The repository (works for private repos the token can read), or None when it does not exist."""
    return await _github_get(f"https://api.github.com/repos/{username}/{name}", token)


async def repository_has_branch(name: str, branch: str, token: str, username: str) -> bool:
    """True when the repository has the branch; False when it (or the repository) does not exist."""
    return await _github_get(f"https://api.github.com/repos/{username}/{name}/branches/{branch}", token) is not None


def _is_copy_of(repository: dict, participant_hotkey: str) -> bool:
    """The repository is the copy of this participant's code (the description names the participant)."""
    return (repository.get("description") or "").endswith(f"Participant: {participant_hotkey}")


async def set_repository_visibility(name: str, private: bool, token: str, username: str) -> bool:
    url = f"https://api.github.com/repos/{username}/{name}"
    async with aiohttp.ClientSession() as session:
        async with session.patch(url, json={"private": private}, headers=_github_headers(token)) as response:
            if response.status == 200:
                return True
            error_text = await response.text()
            logger.error(f"Failed to set private={private} on repository {name}: {response.status} - {error_text}")
            return False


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


def clone_and_push_repository(
    repo_url: str,
    new_repo_url: str,
    github_token: str,
    commit_hash: Optional[str] = None,
    source_github_token: Optional[str] = None,
) -> None:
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
                repo.git.branch("-D", "main")
            except GitCommandError:
                pass
            except Exception as e:
                logger.error(f"Error deleting main branch: {e}. Will continue anyway.")

            repo.git.checkout("--orphan", "main")

            repo.git.add(".")

            # The identity must be set before the commit: a host without a global git identity cannot commit otherwise.
            repo.git.config("--local", "user.name", "GOD Tournament Bot")
            repo.git.config("--local", "user.email", "tournament@god.ai")

            commit_message = f"Tournament winner repository - Commit: {commit_hash[:8] if commit_hash else 'latest'}"
            repo.git.commit("-m", commit_message)

            repo.git.push("origin", "main", "--force")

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
) -> Optional[str]:
    """Upload a tournament participant's repository to GitHub."""
    github_token = config.github_token
    github_username = config.github_username

    if not github_token:
        logger.warning("GitHub token not available, skipping repository upload")
        return None

    if not github_username:
        logger.warning("GitHub username not available, skipping repository upload")
        return None

    try:
        repo_name = participant_repository_name(tournament_id, tournament_type, position)
        description = _participant_repository_description(tournament_id, tournament_type, participant_hotkey, position)

        logger.info(f"Processing tournament participant repository: {training_repo}")
        logger.info(f"Generated name: {repo_name}")

        if await repository_exists(repo_name, github_token, github_username):
            logger.info(f"Repository {repo_name} already exists, will force push to it...")
            new_repo_url = f"https://github.com/{github_username}/{repo_name}.git"
            await update_repository_description(repo_name, description, github_token, github_username)
            # It may be a private backup (empty, or of an earlier winner); it is made public only after the push
            # below has replaced its content, so an earlier winner's code is never exposed.
            existing = await get_repository(repo_name, github_token, github_username)
            make_public = bool(existing and existing.get("private"))
        else:
            logger.info(f"Creating repository: {repo_name}")
            new_repo = await create_github_repository(repo_name, description, github_token, github_username)
            new_repo_url = new_repo["clone_url"]
            make_public = False

        logger.info(f"Cloning and pushing {training_repo}...")
        clone_and_push_repository(
            training_repo,
            new_repo_url,
            github_token,
            commit_hash,
            source_github_token=participant_github_token,
        )
        if make_public and not await set_repository_visibility(repo_name, False, github_token, github_username):
            raise RuntimeError(f"Could not make repository {repo_name} public")

        logger.info(f"Successfully re-uploaded {training_repo} to {new_repo_url}")

        return new_repo_url

    except Exception as e:
        logger.error(f"Error uploading tournament participant repository {training_repo}: {e}")
        return None


async def backup_participant_repository_privately(
    tournament_id: str,
    tournament_type: str,
    participant_hotkey: str,
    training_repo: str,
    commit_hash: str,
    config: Config,
    position: Optional[int] = None,
    participant_github_token: Optional[str] = None,
) -> Optional[str]:
    """Copy a participant's repository at its commit into a private repository in our org.

    Used as soon as a winner is decided, so the code survives the miner deleting their repo before the tournament is
    marked completed. publish_participant_repository makes it public on completion. A copy of this participant that
    already has its main branch is left untouched (the miner's repo may be gone by now); a copy of someone else (the
    winner changed) is overwritten. Returns the URL, or None on failure.
    """
    github_token = config.github_token
    github_username = config.github_username
    if not github_token or not github_username:
        logger.warning("GitHub token/username not available, skipping private repository backup")
        return None

    repo_name = participant_repository_name(tournament_id, tournament_type, position)
    new_repo_url = f"https://github.com/{github_username}/{repo_name}.git"
    description = _participant_repository_description(tournament_id, tournament_type, participant_hotkey, position)
    try:
        repository = await get_repository(repo_name, github_token, github_username)
        if repository is None:
            await create_github_repository(repo_name, description, github_token, github_username, private=True)
        elif _is_copy_of(repository, participant_hotkey) and await repository_has_branch(
            repo_name, "main", github_token, github_username
        ):
            logger.info(f"Private backup {repo_name} of {participant_hotkey} already exists")
            return new_repo_url
        else:
            if not repository.get("private"):
                # Never push a winner's code into a public repo before completion.
                logger.error(f"{repo_name} exists and is public; not backing up {participant_hotkey} into it")
                return None
            # An empty copy (failed push) or a copy of an earlier winner: point it at this participant first.
            if not await update_repository_description(repo_name, description, github_token, github_username):
                return None
        await asyncio.to_thread(
            clone_and_push_repository,
            training_repo,
            new_repo_url,
            github_token,
            commit_hash,
            participant_github_token,
        )
        logger.info(f"Backed up {participant_hotkey}'s repository privately to {new_repo_url}")
        return new_repo_url
    except Exception as e:
        logger.error(f"Error backing up repository privately for {participant_hotkey}: {e}")
        return None


async def publish_participant_repository(
    tournament_id: str,
    tournament_type: str,
    participant_hotkey: str,
    config: Config,
    position: Optional[int] = None,
) -> Optional[str]:
    """Make this participant's private backup (backup_participant_repository_privately) public.

    Returns the URL, or None when there is no backup of this participant with a main branch, or the change fails.
    """
    github_token = getattr(config, "github_token", None)
    github_username = getattr(config, "github_username", None)
    if not github_token or not github_username:
        return None

    repo_name = participant_repository_name(tournament_id, tournament_type, position)
    try:
        repository = await get_repository(repo_name, github_token, github_username)
        if repository is None or not _is_copy_of(repository, participant_hotkey):
            return None
        if not await repository_has_branch(repo_name, "main", github_token, github_username):
            return None
        if repository.get("private") and not await set_repository_visibility(
            repo_name, False, github_token, github_username
        ):
            return None
        new_repo_url = f"https://github.com/{github_username}/{repo_name}.git"
        logger.info(f"Made the backup of {participant_hotkey}'s repository public: {new_repo_url}")
        return new_repo_url
    except Exception as e:
        logger.error(f"Error making the backup repository of {participant_hotkey} public: {e}")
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
