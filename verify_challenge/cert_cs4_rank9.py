"""Recompute the four-block CS lower bound in an empty temporary directory.

The three-block lower bound is the in-tree theorem of Yuchen Liu.
Every four-block test is computed here, including the weighted catalogs.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import sympy as sp

from stabrank_verify import target_vector

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "research" / "cs4_rank9"
sys.path.insert(0, str(SRC))
from measurements import classify, prepare


def build(name):
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++20",
            "-O3",
            "-march=native",
            "-UNDEBUG",
            str(SRC / f"{name}.cpp"),
            "-o",
            name,
        ],
        check=True,
    )


def main():
    if not __debug__:
        raise RuntimeError("The certificate requires assertions.")
    start = time.monotonic()

    def report(message):
        elapsed = time.monotonic() - start
        print(f"[{elapsed:.1f} s] {message}", flush=True)

    target = target_vector("CS", 4)
    assert target.shape == (256, 1)
    for x, entry in enumerate(target):
        assert entry == sp.I ** (x & (x >> 1) & 85).bit_count() / 16
    report("All 256 entries agree with the challenge target.")
    root = Path.cwd()
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        try:
            prepare()
            report("Local contractions and symmetry orbits checked.")
            build("centers")
            subprocess.run(["./centers"], check=True)
            report("Shared checks forced on eight and six terms.")
            build("verify")
            subprocess.run(["./verify", "census"], check=True)
            report("Ordered measurement census complete.")
            classify()
            report("Commuting triples of signed outcomes reconstructed.")
            subprocess.run(["./verify", "finish"], check=True)
        finally:
            os.chdir(root)
    report("All four-block exclusions complete.")
    print("CERTIFIED chi(CS^4) >= 9")


if __name__ == "__main__":
    main()
