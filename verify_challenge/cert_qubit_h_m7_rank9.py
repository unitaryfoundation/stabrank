"""Exact H-type lower bound at seven copies: chi(qubit_H^7) >= 9.

Replays the upstream five-copy/Bell and seven-copy cat certificates, verifies
all 36 mixed and 6 diagonal seven-qubit slice charts, enumerates the complete
six-term five-copy basis dictionary from both exhaustive sources, runs the
diagonal two-slice join and physical Z-check lift bounds, and runs all 15
nondiagonal commuting two-slice joins with an independent Pauli audit.

See research/h7_rank9/proof.md for the full proof.

Printed claim (when every check passes):
    CERTIFIED chi(qubit_H^7) >= 9
"""

from __future__ import annotations

from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "research" / "h7_rank9"

BELL_SCRIPT = Path(__file__).with_name("cert_qubit_h_m7_m9_bell.py")
BELL_CLAIM = "CERTIFIED chi(qubit_H^7) >= 8"
CAT7_SCRIPT = Path(__file__).with_name("cert_cat_m7_rank5_exact.py")
CAT7_CLAIM = "CERTIFIED chi(cat_7) >= 6"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def find_cxx() -> str:
    cxx = os.environ.get("CXX")
    if cxx:
        return cxx
    for candidate in ("c++", "g++", "clang++"):
        path = shutil.which(candidate)
        if path:
            return path
    raise RuntimeError("no C++17 compiler found; set CXX")


def run_prerequisite(script: Path, expected_claim: str) -> None:
    result = subprocess.run(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    print(result.stdout, end="", flush=True)
    require(
        expected_claim in result.stdout.splitlines(),
        f"{script.name} did not print {expected_claim!r}",
    )


def verify_charts() -> None:
    """Verify all 36 mixed and 6 diagonal seven-bit chart identities exactly."""

    def columns(n: int) -> np.ndarray:
        t = np.zeros((1 << n, 2), complex)
        for x, row in enumerate(t):
            w = x.bit_count()
            row[w % 2] = 1j ** (w // 2)
        return t

    def pauli(n: int, x: int, z: int) -> np.ndarray:
        a = np.zeros((1 << n, 1 << n), complex)
        for j in range(1 << n):
            a[j ^ x, j] = (1j ** ((x & z).bit_count())) * ((-1) ** ((j & z).bit_count()))
        return a

    def mixed(a: int, b: int, eps: int, delta: int) -> None:
        x = (1 << (a - 1)) - 2
        z = ((1 << (b - delta)) - 1) << (a - 1)
        P = eps * pauli(7, 3 | (x << 2), (z | delta) << 2)
        D = eps * pauli(5, x, z | delta)
        F = -pauli(7, 5, 5 * delta)
        G = pauli(7, 0, 3)
        A = np.zeros((128, 32), complex)
        B = np.zeros_like(A)
        s = (-1) ** delta
        for j in range(32):
            r = (j & 1) * 2 + (j >> 1) * 8
            A[r, j] = -1
            A[r + 5, j] = s
        A -= P @ A
        B[::4] = np.eye(32) - 1j * D
        B[3::4] = -D @ B[::4]
        require(np.array_equal(A @ A.conj().T, (np.eye(128) - P) @ (np.eye(128) + F)), "A projector")
        require(np.array_equal(B @ B.conj().T, (np.eye(128) - P) @ (np.eye(128) + G)), "B projector")
        require(np.array_equal(F @ G, -G @ F), "FG anticommute")
        require(np.array_equal(A.conj().T @ columns(7), (-1 + s * 1j) * columns(5)), "A target")
        require(np.array_equal(B.conj().T @ columns(7), 2 * columns(5)), "B target")
        M = np.zeros((32, 32), complex)
        for j in range(32):
            r = eps * ((-1) ** ((j & z).bit_count()))
            d = r * ((-1) ** (j & delta))
            if j & 1:
                M[j, j ^ x] += r
                M[j, j] -= 1j * r * d
            else:
                M[j, j] += 1
                M[j, j ^ x] -= 1j * d
        M *= 1 + s * 1j
        require(np.array_equal((-1 + s * 1j) * M, A.conj().T @ B), "M transform")
        require(np.array_equal(M.conj().T @ M, 4 * np.eye(32)), "M unitarity")

    def diagonal(b: int) -> None:
        V = columns(7)
        T = columns(5)
        for x in range(32):
            q = (x & ((1 << (b - 1)) - 1)).bit_count() % 2
            r = x + 64 * q
            require(np.array_equal(V[r + 32 * q], (1j**q) * T[x]), "diag s=0")
            require(np.array_equal(V[r + 32 * (1 - q)], [1j * T[x, 1], T[x, 0]]), "diag s=1")

    count = 0
    for a in (2, 4, 6):
        for b in range(8 - a):
            for eps, delta in product((1, -1), (0, 1)):
                if (delta and not b) or (not delta and a + b == 7):
                    continue
                mixed(a, b, eps, delta)
                count += 1
    for b in range(1, 7):
        diagonal(b)
    require(count == 36, f"expected 36 mixed charts, got {count}")
    print(f"Verified {count} mixed charts and 6 diagonal charts.", flush=True)


def export_catalog(paths: list[Path], out_path: Path) -> None:
    """Export the 21,967 nonsparse five-copy rank-one summands scaled by 8."""
    sys.path.insert(0, str(SRC_DIR))
    try:
        from t7_branch import TARGET, coefficients
        from t7_lower import P, UNITS
    finally:
        sys.path.remove(str(SRC_DIR))

    small = {(a + b * UNITS[1]) % P: complex(a, b) for a, b in product(range(-48, 49), repeat=2)}
    phases = [1, 1j, -1, -1j, 0]
    exact_target = np.array([[phases[UNITS.index(x)] if x else 0 for x in row] for row in TARGET])

    count = 0
    with out_path.open("w") as out:
        for path in paths:
            with path.open() as stream:
                for line in stream:
                    _tag, *raw_codes = line.split()
                    require(len(raw_codes) == 6 and all(len(x) == 32 for x in raw_codes), "bad record")
                    codes = tuple(tuple(-1 if ch == "." else int(ch) for ch in seq) for seq in raw_codes)
                    rays = np.array([[UNITS[u] if u >= 0 else 0 for u in seq] for seq in codes])
                    c = coefficients(rays, TARGET)
                    parts = np.array([[small[int(x) * 8 % P] for x in row] for row in c])
                    exact = np.array([[phases[u] for u in seq] for seq in codes])
                    require(np.array_equal(parts @ exact, 8 * exact_target), "exact reconstruction failed")
                    require(all(a or b for a, b in parts.T), "zero coefficient row")
                    if any(sum(a * d == b * u for u, d in parts.T) > 2 for a, b in parts.T):
                        continue
                    x = parts.T[:, :, None] * exact[:, None, :]
                    require(np.abs(x).max() <= 64, "summand bound exceeded")
                    print(*x.copy().view(np.float64).astype(int).ravel(), file=out)
                    count += 1
    require(count == 21967, f"expected 21967 nonsparse bases, got {count}")
    print(f"Exported {count} nonsparse five-copy bases.", flush=True)


def main() -> None:
    require(__debug__, "Python assertions must remain enabled (do not run with -O)")

    # 1. Replay upstream certificates for chi(H^5) >= 6, Bell peeling, and chi(cat_7) >= 6.
    run_prerequisite(BELL_SCRIPT, BELL_CLAIM)
    run_prerequisite(CAT7_SCRIPT, CAT7_CLAIM)

    # 2. Verify all mixed and diagonal seven-qubit slice charts.
    verify_charts()

    cxx = find_cxx()
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    with tempfile.TemporaryDirectory(prefix="stabrank-h7-rank9-") as tmp_str:
        tmp = Path(tmp_str)
        lib_ext = ".dylib" if sys.platform == "darwin" else ".so"
        branch_lib = tmp / f"branch{lib_ext}"
        zslice_bin = tmp / "zslice"
        slice_bin = tmp / "slice"
        five_txt = tmp / "five.txt"
        bad_txt = tmp / "bad.txt"
        raw_txt = tmp / "raw"
        checks_txt = tmp / "checks"
        graph_txt = tmp / "graph"

        # 3. Compile C++17 kernels with assertions active (no -DNDEBUG).
        shared_flag = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        subprocess.run(
            [cxx, "-std=c++17", "-Wall", "-Wextra", "-O3", *shared_flag,
             str(SRC_DIR / "t7_branch.cpp"), "-o", str(branch_lib)],
            check=True,
        )
        subprocess.run(
            [cxx, "-std=c++17", "-Wall", "-Wextra", "-O3", "-I", str(SRC_DIR),
             str(SRC_DIR / "t7_zslice.cpp"), "-o", str(zslice_bin)],
            check=True,
        )
        subprocess.run(
            [cxx, "-std=c++17", "-Wall", "-Wextra", "-O3", "-DAUDIT", "-I", str(SRC_DIR),
             str(SRC_DIR / "t7_slice.cpp"), "-o", str(slice_bin)],
            check=True,
        )

        # 4. Enumerate both exhaustive five-copy six-term sources.
        subprocess.run(
            [sys.executable, "-u", str(SRC_DIR / "t7_peel_profiles.py"), str(five_txt)],
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-u", str(SRC_DIR / "t7_peel_profiles.py"), str(bad_txt), str(branch_lib)],
            env=env,
            check=True,
        )

        # 5. Export exact scaled summands for all 21,967 nonsparse bases.
        export_catalog([five_txt, bad_txt], raw_txt)

        # 6. Diagonal two-slice join and physical Z-check lift bounds (H <= 9).
        with raw_txt.open("rb") as fin, checks_txt.open("wb") as fout:
            subprocess.run([str(zslice_bin)], stdin=fin, stdout=fout, check=True)
        subprocess.run(
            [sys.executable, str(SRC_DIR / "t7_zgraph.py"), str(checks_txt), str(graph_txt)],
            env=env,
            check=True,
        )

        # 7. All 15 nondiagonal commuting two-slice joins with independent Pauli audit.
        with raw_txt.open("rb") as fin:
            subprocess.run([str(slice_bin)], stdin=fin, check=True)

    print("CERTIFIED chi(qubit_H^7) >= 9")


if __name__ == "__main__":
    main()
