"""Recompute the nine-site lower bound in a new temporary directory."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import sympy as sp

from cert_cat_m8_pauli import verify_base
from stabrank_verify import target_vector

SRC = Path(__file__).resolve().parents[1] / "research" / "cat_m9_rank9"
sys.path.insert(0, str(SRC))
from enumerate_cases import classify, prepare_inputs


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
    t0 = time.monotonic()

    def report(message):
        elapsed = time.monotonic() - t0
        print(f"[{elapsed:.1f} s] {message}", flush=True)

    target = target_vector("cat", 9)
    assert target.shape == (512, 1)
    for x, entry in enumerate(target):
        w = x.bit_count()
        assert entry == (0 if w % 2 else sp.I ** (w // 2) / 16)
    report("Challenge target checked.")
    root = Path.cwd()
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        try:
            base = Path.cwd() / "seven"
            base.mkdir()
            verify_base(base)
            report("Seven-site bound regenerated.")
            build("centers")
            build("verify")
            report("Compiled the two checkers.")
            prepare_inputs()
            report("Generated support directions and ordered measurements.")
            with open("directions") as data:
                subprocess.run(["./centers"], stdin=data, check=True)
            report("A shared check is necessary at both levels.")
            subprocess.run(["./verify", "census"], check=True)
            report("Second measurements classified.")
            classify()
            report("Computed planes, transport maps and local groups.")
            subprocess.run(["./verify", "finish"], check=True)
        finally:
            os.chdir(root)
    report("All exclusions completed.")
    print("CERTIFIED chi(cat_9) >= 9")


if __name__ == "__main__":
    main()
