"""Static-safe tests for notebook Git workflow helpers using local temporary repositories."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.github_workflow import (
    BRANCH_MAPPING,
    assigned_branch,
    contains_secret_path,
    detect_environment,
    get_colab_token,
    get_kaggle_token,
    safe_commit_and_push,
    safe_staged_paths,
)


class _KaggleClient:
    def __init__(self, value: str) -> None:
        self.value = value

    def get_secret(self, name: str) -> str:
        assert name == "GITHUB_TOKEN"
        return self.value


class _ColabUserData:
    def __init__(self, value: str) -> None:
        self.value = value

    def get(self, name: str) -> str:
        assert name == "GITHUB_TOKEN"
        return self.value


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _local_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "audit@example.invalid")
    _git(repo, "config", "user.name", "Audit User")
    (repo / "README.md").write_text("test\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial")
    _git(repo, "branch", "-M", "main")
    return repo


def test_environment_detection() -> None:
    assert detect_environment({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}) == "kaggle"
    assert detect_environment({"COLAB_GPU": "T4"}) == "colab"
    assert detect_environment({}) == "local"


def test_kaggle_and_colab_secret_mocks() -> None:
    assert get_kaggle_token(client=_KaggleClient("mock-kaggle")) == "mock-kaggle"
    assert get_colab_token(userdata=_ColabUserData("mock-colab")) == "mock-colab"


def test_secure_fallback_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.github_workflow.getpass.getpass", lambda prompt: "")
    from src.github_workflow import get_github_token

    with pytest.raises(RuntimeError):
        get_github_token("local")


def test_exact_branch_mapping() -> None:
    assert BRANCH_MAPPING == {
        "senda": "feature/senda-ann",
        "hiba": "feature/hiba-ann",
        "maram": "feature/maram-ann",
        "sara": "feature/sara-taguchi",
        "ala": "feature/ala-ensemble",
        "adem": "feature/adem-ensemble",
        "taher": "feature/taher-ensemble",
    }
    assert assigned_branch("senda") == "feature/senda-ann"


def test_secret_paths_and_staging() -> None:
    assert contains_secret_path(".env")
    assert contains_secret_path("secrets/github_token.txt")
    with pytest.raises(ValueError):
        safe_staged_paths(["notebooks/member.ipynb", ".env"])


def test_reject_main_and_cross_member_push(tmp_path: Path) -> None:
    repo = _local_repo(tmp_path)
    (repo / "member.txt").write_text("work\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="outside feature/hiba-ann"):
        safe_commit_and_push(
            repo,
            "hiba",
            ["member.txt"],
            "invalid main commit",
            token="mock-token",
        )

    _git(repo, "checkout", "-b", "feature/hiba-ann")
    with pytest.raises(RuntimeError, match="outside feature/senda-ann"):
        safe_commit_and_push(
            repo,
            "senda",
            ["member.txt"],
            "invalid cross-member commit",
            token=None,
        )
