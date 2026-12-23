"""The in-tree footprint cap: what one pull request may add next to a bound."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "verify_challenge"))

import submission_footprint as fp  # noqa: E402


def _added(path: str, size: int, binary: bool = False) -> fp.Change:
    return fp.Change(path=path, added=True, size=size, growth=size, binary=binary)


def test_ordinary_submission_passes() -> None:
    changes = [
        _added("bounds/cat-m9-lower-8.json", 3_000),
        _added("verify_challenge/cert_cat_bell_moments.py", 9_000),
        _added("research/cat_bell_moments/proof.md", 13_000),
    ]
    assert fp.check(changes) == []


def test_file_count_is_capped_across_research_and_verify_challenge() -> None:
    half = fp.MAX_SUPPORT_FILES // 2 + 1
    changes = [_added(f"research/x/out/{i}.json", 100) for i in range(half)]
    changes += [_added(f"verify_challenge/cert_x_{i}.py", 100) for i in range(half)]
    problems = fp.check(changes)
    assert len(problems) == 1 and "files" in problems[0]
    assert fp.check(changes[: fp.MAX_SUPPORT_FILES]) == []


def test_bound_files_do_not_count_toward_the_cap() -> None:
    changes = [_added(f"bounds/S-m{i}-lower-2.json", 2_000) for i in range(40)]
    assert fp.check(changes) == []


def test_total_bytes_are_capped() -> None:
    each = fp.MAX_FILE_BYTES
    count = fp.MAX_SUPPORT_BYTES // each + 1
    assert count <= fp.MAX_SUPPORT_FILES
    changes = [_added(f"research/x/table{i}.json", each) for i in range(count)]
    problems = fp.check(changes)
    assert len(problems) == 1 and "grow by" in problems[0]


def test_single_file_cap_applies_to_bounds_too() -> None:
    problems = fp.check([_added("bounds/S-m4-upper-4.json", fp.MAX_FILE_BYTES + 1)])
    assert len(problems) == 1 and "bounds/S-m4-upper-4.json" in problems[0]


@pytest.mark.parametrize("name", ["inputs.zip", "cover.npz", "log.jsonl.xz", "a.tar.gz"])
def test_archives_are_refused_by_name(name: str) -> None:
    problems = fp.check([_added(f"research/x/{name}", 10)])
    assert len(problems) == 1 and "archive" in problems[0]


def test_binary_content_is_refused() -> None:
    problems = fp.check([_added("research/x/table.dat", 10, binary=True)])
    assert len(problems) == 1 and "binary" in problems[0]


def test_editing_an_existing_file_counts_only_its_growth() -> None:
    big = 20 * fp.MAX_FILE_BYTES
    untouched_size = fp.Change("research/old/reps.json", added=False, size=big, growth=0, binary=False)
    shrunk = fp.Change("research/old/reps.json", added=False, size=big, growth=-500, binary=False)
    assert fp.check([untouched_size]) == []
    assert fp.check([shrunk]) == []
    grown = fp.Change("research/old/reps.json", added=False, size=big, growth=fp.MAX_SUPPORT_BYTES + 1,
                      binary=False)
    assert len(fp.check([grown])) == 2  # the file itself, and the byte total


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True,
    )


def _repo_with_branch(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "research" / "old").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "research" / "old" / "notes.md").write_text("x" * 100)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "submission")
    return repo


def test_collect_reads_added_and_modified_files_from_git(tmp_path: Path) -> None:
    repo = _repo_with_branch(tmp_path)
    (repo / "research" / "old" / "notes.md").write_text("x" * 250)
    (repo / "research" / "new").mkdir()
    (repo / "research" / "new" / "proof.md").write_text("y" * 40)
    (repo / "research" / "new" / "blob.dat").write_bytes(b"\x00\x01\x02" * 50)
    (repo / "docs" / "index.html").write_text("z" * 10_000)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "submission")

    changes = {c.path: c for c in fp.collect("main", "HEAD", str(repo))}
    assert set(changes) == {"research/old/notes.md", "research/new/proof.md", "research/new/blob.dat"}
    assert changes["research/old/notes.md"] == fp.Change(
        "research/old/notes.md", added=False, size=250, growth=150, binary=False)
    assert changes["research/new/proof.md"] == fp.Change(
        "research/new/proof.md", added=True, size=40, growth=40, binary=False)
    assert changes["research/new/blob.dat"].binary


def test_collect_diffs_against_the_merge_base(tmp_path: Path) -> None:
    repo = _repo_with_branch(tmp_path)
    (repo / "research" / "mine.md").write_text("mine")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "submission")
    _git(repo, "checkout", "-q", "main")
    (repo / "research" / "theirs.md").write_text("landed on main meanwhile")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "other work")

    assert [c.path for c in fp.collect("main", "submission", str(repo))] == ["research/mine.md"]


def test_collect_on_a_test_merge_counts_from_its_first_parent(tmp_path: Path) -> None:
    """CI runs on the test merge of a pull request into the tip of the base branch."""
    repo = _repo_with_branch(tmp_path)
    branched_from = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
    ).stdout.strip()
    (repo / "research" / "mine.md").write_text("mine")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "submission")
    _git(repo, "checkout", "-q", "main")
    (repo / "research" / "theirs.md").write_text("landed on main meanwhile")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "other work")
    _git(repo, "merge", "-q", "--no-ff", "-m", "test merge", "submission")

    assert [c.path for c in fp.collect("HEAD^1", "HEAD", str(repo))] == ["research/mine.md"]
    # The commit the branch started from is an ancestor of the merge, so a diff
    # from there also shows what reached main after the branch was cut.
    assert sorted(c.path for c in fp.collect(branched_from, "HEAD", str(repo))) == [
        "research/mine.md", "research/theirs.md"]


def test_main_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo_with_branch(tmp_path)
    (repo / "research" / "proof.md").write_text("fine")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "small")
    assert fp.main(["main", "HEAD", "--repo", str(repo)]) == 0

    (repo / "research" / "inputs.zip").write_bytes(b"PK\x03\x04" + b"\x00" * 64)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "archive")
    assert fp.main(["main", "HEAD", "--repo", str(repo)]) == 1
    assert "research/inputs.zip" in capsys.readouterr().out
