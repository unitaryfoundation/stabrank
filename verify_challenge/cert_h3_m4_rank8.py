"""Exact four-copy exclusion, recomputed from the target and the qutrit geometry."""

from pathlib import Path
import os
import subprocess
import tempfile

import sympy as sp

from stabrank_verify import target_vector

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "research" / "h3_m4_rank8"


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for the check.")
    target = target_vector("H3", 4)
    assert target.shape == (81, 1)
    z = 1 + sp.sqrt(3)
    for x, value in enumerate(target):
        count = sum(x // (3**j) % 3 == 0 for j in range(4))
        assert sp.simplify(value * (6 + 2 * sp.sqrt(3)) ** 2 - z**count) == 0
    print("All 81 amplitudes agree with the challenge target.", flush=True)
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "verify"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++20",
                "-O3",
                "-march=native",
                "-UNDEBUG",
                str(SRC / "verify.cpp"),
                "-o",
                str(exe),
            ],
            cwd=work,
            check=True,
        )
        subprocess.run([str(exe)], cwd=work, check=True)
    print("CERTIFIED chi(H3^4) >= 8")


if __name__ == "__main__":
    main()
