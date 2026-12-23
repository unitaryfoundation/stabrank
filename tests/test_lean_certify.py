"""lean_certify.py: the mathlib cache is fetched once, and the thread limit has a default."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "verify_challenge"))

import lean_certify  # noqa: E402


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[tuple[list[str], dict[str, str]]]]:
    """A scratch repository with one Lean-tier bound, and a record of the lake calls made in it."""
    (tmp_path / "bounds").mkdir()
    (tmp_path / "lean_proofs").mkdir()
    (tmp_path / "bounds" / "S-m3-upper-4.json").write_text(
        json.dumps({"lean": {"module": "LeanProofs.StrangeM3", "theorem": "t"}}))
    monkeypatch.setattr(lean_certify, "ROOT", str(tmp_path))
    monkeypatch.setattr(lean_certify, "LEAN", str(tmp_path / "lean_proofs"))
    monkeypatch.setattr(lean_certify, "CERTS", str(tmp_path / "certs"))
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs["env"])))
        return subprocess.CompletedProcess(cmd, 0, stdout="Build completed successfully\n", stderr="")

    monkeypatch.setattr(lean_certify.subprocess, "run", fake_run)
    return tmp_path, calls


def test_cache_is_fetched_before_the_first_build(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    root, calls = tree
    monkeypatch.delenv("LEAN_NUM_THREADS", raising=False)
    assert lean_certify.main() == 0
    assert [cmd for cmd, _ in calls] == [
        ["lake", "exe", "cache", "get"], ["lake", "build", "LeanProofs.StrangeM3"]]
    assert all(env["LEAN_NUM_THREADS"] == "2" for _, env in calls)
    assert json.loads((root / "certs" / "lean-LeanProofs-StrangeM3.json").read_text())["ok"] is True


def test_cache_is_not_fetched_over_an_existing_mathlib_build(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    root, calls = tree
    (root / "lean_proofs" / ".lake" / "packages" / "mathlib" / ".lake" / "build").mkdir(parents=True)
    monkeypatch.setenv("LEAN_NUM_THREADS", "6")
    assert lean_certify.main() == 0
    assert [cmd for cmd, _ in calls] == [["lake", "build", "LeanProofs.StrangeM3"]]
    assert calls[0][1]["LEAN_NUM_THREADS"] == "6"


def test_a_failed_download_does_not_stop_the_build(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    root, calls = tree

    def flaky_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs["env"])))
        code = 1 if cmd[:2] == ["lake", "exe"] else 0
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr="")

    monkeypatch.setattr(lean_certify.subprocess, "run", flaky_run)
    assert lean_certify.main() == 0
    assert [cmd[1] for cmd, _ in calls] == ["exe", "build"]
