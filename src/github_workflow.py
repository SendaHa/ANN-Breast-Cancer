"""Reusable secure GitHub workflow primitives. Designed for notebooks and unit tests."""

from __future__ import annotations

import getpass
import os
import subprocess
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence


BRANCH_MAPPING = {
    "senda": "feature/senda-ann",
    "hiba": "feature/hiba-ann",
    "maram": "feature/maram-ann",
    "sara": "feature/sara-taguchi",
    "ala": "feature/ala-ensemble",
    "adem": "feature/adem-ensemble",
    "taher": "feature/taher-ensemble",
}

SECRET_PATH_MARKERS = ("token", "credential", ".env", "private_key", "id_rsa", ".pem")


def detect_environment(environ: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if environ is None else environ

    if env.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"

    if env.get("COLAB_GPU") or "google.colab" in str(env.get("PYTHONPATH", "")):
        return "colab"

    if environ is None and Path("/kaggle/working").exists():
        return "kaggle"

    return "local"
def get_kaggle_token(secret_name: str = "GITHUB_TOKEN", client: Optional[object] = None) -> str:
    if client is None:
        try:
            from kaggle_secrets import UserSecretsClient
            client = UserSecretsClient()
        except ImportError as exc:
            raise RuntimeError("Kaggle Secrets API is unavailable.") from exc
    token = str(client.get_secret(secret_name)).strip()
    if not token:
        raise RuntimeError("The Kaggle GitHub token secret is empty.")
    return token


def get_colab_token(secret_name: str = "GITHUB_TOKEN", userdata: Optional[object] = None) -> str:
    if userdata is None:
        try:
            from google.colab import userdata
        except ImportError as exc:
            raise RuntimeError("Google Colab Secrets API is unavailable.") from exc
    token = str(userdata.get(secret_name)).strip()
    if not token:
        raise RuntimeError("The Colab GitHub token secret is empty.")
    return token


def get_github_token(
    environment: Optional[str] = None,
    kaggle_client: Optional[object] = None,
    colab_userdata: Optional[object] = None,
) -> str:
    environment = environment or detect_environment()
    try:
        if environment == "kaggle":
            return get_kaggle_token(client=kaggle_client)
        if environment == "colab":
            return get_colab_token(userdata=colab_userdata)
    except RuntimeError:
        pass
    token = str(getpass.getpass("GitHub token (input is hidden):")).strip()
    if not token:
        raise RuntimeError("GitHub token was not provided.")
    return token


def assigned_branch(member_slug: str) -> str:
    try:
        return BRANCH_MAPPING[member_slug.strip().lower()]
    except KeyError as exc:
        raise ValueError(f"No assigned branch for member '{member_slug}'.") from exc


def validate_repository_url(url: str) -> None:
    normalized = url.strip().lower()
    if not normalized.startswith("https://github.com/") and not normalized.startswith("git@github.com:"):
        raise ValueError("Repository URL must target GitHub.")


def prepare_repository(
    repository_url: str,
    destination: Path,
    member_slug: str,
    base_branch: str = "main",
    token: Optional[str] = None,
) -> Path:
    validate_repository_url(repository_url)
    destination = destination.resolve()
    if not (destination / ".git").exists():
        if destination.exists() and any(destination.iterdir()):
            raise RuntimeError("Refusing to clone into an existing non-empty directory.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            ["git", "clone", repository_url, str(destination)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError("Clone failed; credential-bearing details were suppressed.")
    remote = run_git(destination, ["remote", "get-url", "origin"])
    if "github.com/" not in remote.lower():
        raise RuntimeError("Unexpected repository remote.")
    prepare_assigned_branch(destination, member_slug, base_branch=base_branch, token=token)
    return destination


def contains_secret_path(path: str) -> bool:
    lower = str(path).replace("\\", "/").lower()
    return any(marker in lower for marker in SECRET_PATH_MARKERS)


def safe_staged_paths(paths: Iterable[str]) -> Sequence[str]:
    staged = []
    for path in paths:
        if contains_secret_path(path):
            raise ValueError(f"Refusing secret-like path: {path}")
        staged.append(path)
    return staged


def run_git(
    repo: Path,
    args: Sequence[str],
    token: Optional[str] = None,
    timeout: int = 120,
) -> str:
    env = os.environ.copy()
    askpass = None
    if token:
        env["GITHUB_TOKEN"] = token
        env["GIT_TERMINAL_PROMPT"] = "0"
        if os.name == "nt":
            askpass = repo.parent / f".git-askpass-{os.getpid()}.cmd"
            askpass.write_text("@echo off\necho %GITHUB_TOKEN%\n", encoding="ascii")
        else:
            askpass = repo.parent / f".git-askpass-{os.getpid()}.sh"
            askpass.write_text("#!/bin/sh\nprintf '%s\\n' \"$GITHUB_TOKEN\"\n", encoding="ascii")
            askpass.chmod(0o700)
        env["GIT_ASKPASS"] = str(askpass)
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    finally:
        if askpass is not None:
            askpass.unlink(missing_ok=True)
    if result.returncode != 0:
        raise RuntimeError("Git command failed; credential-bearing details are suppressed.")
    return result.stdout.strip()


def prepare_assigned_branch(
    repo: Path,
    member_slug: str,
    base_branch: str = "main",
    token: Optional[str] = None,
) -> str:
    branch = assigned_branch(member_slug)
    if branch == "main" or branch.startswith("main/"):
        raise ValueError("Member branch cannot be main.")
    run_git(repo, ["fetch", "origin"], token=token)
    local = run_git(repo, ["branch", "--list", branch])
    remote = run_git(repo, ["ls-remote", "--heads", "origin", branch], token=token)
    if local:
        run_git(repo, ["checkout", branch], token=token)
    elif remote:
        run_git(repo, ["checkout", "-B", branch, f"origin/{branch}"], token=token)
    else:
        run_git(repo, ["checkout", "-B", branch, f"origin/{base_branch}"], token=token)
    current = run_git(repo, ["branch", "--show-current"])
    if current != branch:
        raise RuntimeError(f"Expected {branch}, found {current}.")
    return current


def safe_commit_and_push(
    repo: Path,
    member_slug: str,
    permitted_paths: Sequence[str],
    message: str,
    token: Optional[str] = None,
) -> None:
    branch = assigned_branch(member_slug)
    current = run_git(repo, ["branch", "--show-current"])
    if current != branch:
        raise RuntimeError(f"Refusing commit/push outside {branch}; current branch is {current}.")
    staged = safe_staged_paths(permitted_paths)
    if not staged:
        raise RuntimeError("No permitted member files were provided.")
    run_git(repo, ["add", "--", *staged], token=token)
    status = run_git(repo, ["diff", "--cached", "--name-only"])
    if not status:
        raise RuntimeError("No permitted changes are staged.")
    for path in status.splitlines():
        if contains_secret_path(path):
            raise RuntimeError(f"Secret-like staged path refused: {path}")
    run_git(repo, ["commit", "-m", message], token=token)
    current = run_git(repo, ["branch", "--show-current"])
    if current != branch:
        raise RuntimeError("Branch changed before push; push refused.")
    run_git(repo, ["push", "origin", branch], token=token)


def pr_instructions(member_slug: str) -> str:
    branch = assigned_branch(member_slug)
    return f"Open a Pull Request from `{branch}` to `main`; do not merge or push to main directly."
