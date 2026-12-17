"""Exact certificate for chi(cat_10) >= 9.

Prints:
    CERTIFIED chi(cat_10) >= 9

Rebuilds the entire exact exclusion of eight-term stabilizer decompositions of
|cat_10> from scratch in a temporary working directory using integer and
Gaussian-integer arithmetic with no floating-point margins and no stored search
outputs. See research/cat_m10_rank9/proof.md for the proof and stage map.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "research" / "cat_m10_rank9"
sys.path.insert(0, str(ROOT / "verify_challenge"))

from stabrank_verify import target_vector  # noqa: E402


def _check_target_matches_challenge():
    """Confirm that the C++ catket(10) convention matches stabrank_verify.target_vector('cat', 10)."""
    target = target_vector("cat", 10)
    scale = sp.Integer(2) ** sp.Rational(1 - 10, 2)
    for x in range(1024):
        w = x.bit_count()
        expected = 0 if (w & 1) else scale * (sp.I ** (w // 2))
        assert target[x] == expected, f"cat_10 amplitude mismatch at x={x}"


def _pick_cxx():
    env = os.environ.get("CXX")
    if env:
        return env
    for cand in ("clang++", "g++"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("No C++20 compiler found (tried clang++, g++).")


def _compile(cxx: str, src: Path, out: Path, inc: Path):
    cmd = [cxx, "-std=c++20", "-O3", "-pthread", f"-I{inc}", str(src), "-o", str(out)]
    subprocess.run(cmd, check=True)


def _run(cmd, cwd: Path, stdin_path: Path | None = None, stdout_path: Path | None = None):
    fin = open(stdin_path, "rb") if stdin_path else None
    fout = open(stdout_path, "wb") if stdout_path else None
    try:
        subprocess.run(cmd, cwd=cwd, stdin=fin, stdout=fout, check=True)
    finally:
        if fin:
            fin.close()
        if fout:
            fout.close()


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    t_start = time.monotonic()
    jobs = max(1, os.cpu_count() or 1)

    _check_target_matches_challenge()
    print(f"[0/8] Challenge target |cat_10> verified (jobs={jobs}).", flush=True)

    cxx = _pick_cxx()
    with tempfile.TemporaryDirectory(prefix="cat10_cert_") as tmp_str:
        tmp = Path(tmp_str)
        (tmp / "catalog").mkdir()
        shutil.copy2(SRC_DIR / "keep.txt", tmp / "keep.txt")

        stage_base = tmp / "stage_base"
        stage_four = tmp / "stage_four"
        stage_planes = tmp / "stage_planes"
        _compile(cxx, SRC_DIR / "stage_base.cpp", stage_base, SRC_DIR)
        _compile(cxx, SRC_DIR / "stage_four.cpp", stage_four, SRC_DIR)
        _compile(cxx, SRC_DIR / "stage_planes.cpp", stage_planes, SRC_DIR)
        print(f"[1/8] Compiled exact C++20 stages in {time.monotonic() - t_start:.1f}s.", flush=True)

        # Six-site optimal triples, eight-site base, and real Gram exclusion.
        t0 = time.monotonic()
        _run([sys.executable, "-B", str(SRC_DIR / "cat_prep.py"), "six_site"], cwd=tmp)
        _run([str(stage_base), "base8", str(jobs)], cwd=tmp, stdout_path=tmp / "base8.expected")
        _run([str(stage_base), "realgram", str(jobs)], cwd=tmp, stdout_path=tmp / "realgram.expected")
        print(f"[2/8] Six- and eight-site bases + real Gram checked in {time.monotonic() - t0:.1f}s.", flush=True)

        # 2,800 commuting-pair representatives and exact Pauli census.
        t0 = time.monotonic()
        _run([sys.executable, "-B", str(SRC_DIR / "cat_prep.py"), "patterns"], cwd=tmp)
        _run([str(stage_base), "census", str(jobs)], cwd=tmp,
             stdin_path=tmp / "pairs.txt", stdout_path=tmp / "census.expected")
        _run([sys.executable, "-B", str(SRC_DIR / "cat_prep.py"), "prepare"], cwd=tmp)
        print(f"[3/8] Census over all 2,800 pair orbits checked in {time.monotonic() - t0:.1f}s.", flush=True)

        # Four-term classification on all6, n7, and more.
        t0 = time.monotonic()
        _run([str(stage_four), "four", str(jobs)], cwd=tmp,
             stdin_path=tmp / "all6.txt", stdout_path=tmp / "all6a.expected")
        _run([str(stage_four), "four", str(jobs)], cwd=tmp,
             stdin_path=tmp / "n7.txt", stdout_path=tmp / "four7a.expected")
        _run([str(stage_four), "four", str(jobs)], cwd=tmp,
             stdin_path=tmp / "more.txt", stdout_path=tmp / "more.expected")
        _run([sys.executable, "-B", str(SRC_DIR / "cat_prep.py"), "split"], cwd=tmp)
        print(f"[4/8] Four-term classification & plane split checked in {time.monotonic() - t0:.1f}s.", flush=True)

        # Unshared six-qubit targets and rank-3 local check assignments.
        t0 = time.monotonic()
        _run([str(stage_base), "unshared", str(jobs)], cwd=tmp,
             stdin_path=tmp / "n6b.txt", stdout_path=tmp / "unshared.expected")
        _run([str(stage_planes), "local"], cwd=tmp,
             stdin_path=tmp / "orients.txt", stdout_path=tmp / "local.expected")
        print(f"[5/8] Unshared targets and local rank-3 assignments checked in {time.monotonic() - t0:.1f}s.", flush=True)

        # Build all 52 weighted quartet lists.
        t0 = time.monotonic()
        _run([str(stage_four), "cache", str(jobs)], cwd=tmp,
             stdin_path=tmp / "jobs.txt", stdout_path=tmp / "cache.expected")
        n_jobs = len((tmp / "jobs.txt").read_text().splitlines())
        n_cache = len((tmp / "cache.expected").read_text().splitlines())
        assert n_jobs == n_cache == 52, f"expected 52 quartet catalogs, got {n_cache}/{n_jobs}"
        print(f"[6/8] All 52 weighted quartet lists built in {time.monotonic() - t0:.1f}s.", flush=True)

        # Compare all 133 plane classes and verify every six-term lift fails.
        t0 = time.monotonic()
        _run([str(stage_planes), "six", str(jobs)], cwd=tmp,
             stdin_path=tmp / "panels.txt", stdout_path=tmp / "planes_search.expected")
        rows = [line.split() for line in (tmp / "planes_search.expected").read_text().splitlines()]
        assert len(rows) == 133, f"expected 133 plane classes, got {len(rows)}"
        total_sols = sum(int(r[12]) for r in rows)
        total_s0 = sum(int(r[13]) for r in rows)
        total_s1 = sum(int(r[14]) for r in rows)
        total_s2 = sum(int(r[15]) for r in rows)
        assert total_sols == total_s0 + total_s1 + total_s2 == 110166, (
            f"lift count mismatch: {total_sols} vs {total_s0}+{total_s1}+{total_s2}"
        )
        print(
            f"[7/8] All 133 plane classes verified ({total_sols} six-term lifts excluded: "
            f"{total_s0} + {total_s1} + {total_s2}) in {time.monotonic() - t0:.1f}s.",
            flush=True,
        )

    print(f"[8/8] Total wall time: {time.monotonic() - t_start:.1f}s.", flush=True)
    print("CERTIFIED chi(cat_10) >= 9")


if __name__ == "__main__":
    main()
