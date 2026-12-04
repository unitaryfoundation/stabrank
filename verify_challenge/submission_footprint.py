"""Check that a pull request keeps a submission's in-tree footprint small.

Every file a submission commits is cloned by every later contributor and read
by every later reviewer, so the board caps what one pull request may add next
to its bound: a handful of text files, no archives. The rule and the reasons
are in CONTRIBUTING.md under "Keep the submission small".

    python verify_challenge/submission_footprint.py [BASE] [HEAD]

BASE defaults to origin/main and HEAD to the current commit. The diff is taken
from their merge base, so work that reached BASE after the branch was cut is
not counted. Exits 1 and lists every problem if the pull request is over a
limit. Standard library only, so CI can run the base branch's copy on its own.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

# Where a submission lives. Other directories have their own owners: docs/ is
# rebuilt by CI, certs/ is written by CI, and library code is ordinary review.
WATCHED = ("bounds/", "verify_challenge/", "research/")
# One bound file per cell is the submission itself and is sized by the schema;
# everything committed to support it shares one budget.
SUPPORT = ("verify_challenge/", "research/")

MAX_SUPPORT_FILES = 15
MAX_SUPPORT_BYTES = 1 << 20
MAX_FILE_BYTES = 512 * 1024

ARCHIVE_SUFFIXES = (
    ".zip", ".gz", ".tgz", ".xz", ".bz2", ".zst", ".7z", ".tar", ".rar", ".npz", ".npy", ".pkl",
)


def _absent(sha: str) -> bool:
    # git writes the all-zero id for the missing side of an addition, at
    # whatever length the repository's hash has.
    return sha.strip("0") == ""


@dataclass(frozen=True)
class Change:
    """One file the pull request added or modified, measured at its head."""

    path: str
    added: bool
    size: int
    # Bytes over the base version; the whole size for an added file. Negative
    # when an edit shrank the file.
    growth: int
    binary: bool


def _kib(n: int) -> str:
    return f"{n / 1024:.0f} KiB"


def check(changes: Sequence[Change]) -> list[str]:
    """Return one line per violated limit; an empty list means the footprint is fine."""
    problems: list[str] = []
    for c in changes:
        if not c.path.startswith(WATCHED):
            continue
        # A file that was already in the tree and did not grow costs nothing new.
        if not c.added and c.growth <= 0:
            continue
        if c.path.lower().endswith(ARCHIVE_SUFFIXES):
            problems.append(f"{c.path}: archive files are not accepted; commit sources as plain "
                            "text and regenerate data in the certificate")
        elif c.binary:
            problems.append(f"{c.path}: binary files are not accepted; a submission is text a "
                            "reviewer can read in the diff")
        elif c.size > MAX_FILE_BYTES:
            problems.append(f"{c.path}: {_kib(c.size)}, over the {_kib(MAX_FILE_BYTES)} limit "
                            "for a single file")

    support = [c for c in changes if c.path.startswith(SUPPORT)]
    added = [c for c in support if c.added]
    if len(added) > MAX_SUPPORT_FILES:
        problems.append(f"{len(added)} files added under research/ and verify_challenge/, over "
                        f"the limit of {MAX_SUPPORT_FILES}")
    grown = sum(max(c.growth, 0) for c in support)
    if grown > MAX_SUPPORT_BYTES:
        problems.append(f"research/ and verify_challenge/ grow by {_kib(grown)}, over the limit "
                        f"of {_kib(MAX_SUPPORT_BYTES)} in total")
    return problems


def _git(repo: str, args: Sequence[str], stdin: str | None = None) -> str:
    return subprocess.run(
        ["git", "-C", repo, *args], input=stdin, check=True, capture_output=True,
        encoding="utf-8", errors="surrogateescape",
    ).stdout


def collect(base: str, head: str, repo: str = ".") -> list[Change]:
    """List what HEAD adds or modifies in the watched directories since its merge base with BASE."""
    span = f"{base}...{head}"
    # Renames are reported as an addition: a moved file is a new path, and
    # leaving detection on would let a rewrite ride in on an old name.
    common = ["--no-renames", "--diff-filter=AM", "-z", span, "--", *WATCHED]
    raw = _git(repo, ["diff", "--raw", "--no-abbrev", *common]).split("\0")
    entries: list[tuple[str, str, str]] = []
    for meta, path in zip(raw[0::2], raw[1::2]):
        _, _, old, new, _ = meta.split(" ")
        entries.append((path, old, new))

    # git's own text/binary decision, so the check and the diff view agree.
    numstat = _git(repo, ["diff", "--numstat", *common]).split("\0")
    binary = {line.split("\t", 2)[2] for line in numstat if line.startswith("-\t-\t")}

    shas = sorted({s for _, old, new in entries for s in (old, new) if not _absent(s)})
    sizes: dict[str, int] = {}
    if shas:
        for line in _git(repo, ["cat-file", "--batch-check"], "\n".join(shas) + "\n").splitlines():
            sha, _, size = line.split(" ")
            sizes[sha] = int(size)

    changes: list[Change] = []
    for path, old, new in entries:
        was = 0 if _absent(old) else sizes[old]
        changes.append(Change(path=path, added=_absent(old), size=sizes[new],
                              growth=sizes[new] - was, binary=path in binary))
    return changes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("base", nargs="?", default="origin/main")
    parser.add_argument("head", nargs="?", default="HEAD")
    parser.add_argument("--repo", default=".", help="path of the git checkout (default: here)")
    args = parser.parse_args(argv)

    changes = collect(args.base, args.head, args.repo)
    support = [c for c in changes if c.path.startswith(SUPPORT)]
    print(f"{sum(c.added for c in support)} of {MAX_SUPPORT_FILES} files and "
          f"{_kib(sum(max(c.growth, 0) for c in support))} of {_kib(MAX_SUPPORT_BYTES)} added under "
          "research/ and verify_challenge/")
    problems = check(changes)
    prefix = "::error::" if os.environ.get("GITHUB_ACTIONS") else "FAIL: "
    for line in problems:
        print(prefix + line)
    if problems:
        print("See CONTRIBUTING.md, \"Keep the submission small\".")
        return 1
    print("footprint ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
