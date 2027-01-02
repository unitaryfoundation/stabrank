"""Exact four-copy exclusion, recomputed from amplitudes and stabilizer geometry."""

from pathlib import Path
import os
import subprocess
import tempfile
import sympy as sp
from stabrank_verify import target_vector

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "research" / "t3_m4_rank9"


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for the check.")
    target = target_vector("T3", 4)
    assert target.shape == (81, 1)
    z = sp.exp(2 * sp.pi * sp.I / 9)
    for x, value in enumerate(target):
        weight = sum(x // (3**j) % 3 for j in range(4))
        assert sp.simplify(9 * value / z**weight) == 1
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
    print("CERTIFIED chi(T3^4) >= 9")


if __name__ == "__main__":
    main()
