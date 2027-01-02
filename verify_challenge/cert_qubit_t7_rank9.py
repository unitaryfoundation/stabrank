"""Recompute the exact face-state bounds at seven and eight copies."""

import os
from itertools import combinations, product
from math import comb
from pathlib import Path
import subprocess
import tempfile

import sympy as sp

from stabrank_verify import orbit_state


SOURCE = Path(__file__).resolve().parents[1] / "research" / "qubit_t7_rank9" / "verify.cpp"


def check_state():
    a, b = orbit_state("qubit_T")
    i = sp.I
    z = (1 + i) * (sp.sqrt(3) - 1) / 2
    assert a.is_positive is True
    assert sp.simplify(sp.expand_complex((b - a * z) * a.conjugate())) == 0
    assert sp.expand(z**2 + (1 + i) * z - i) == 0
    other = z.subs(sp.sqrt(3), -sp.sqrt(3))
    assert sp.expand(sp.conjugate(z) * other) == -1

    # Three unnormalized four-bit columns. Tensor twice and contract a site.
    alpha, beta, gamma = z - z**2, -i * z**2, z**2 - i * z
    for x, y, u, v in product((0, 1), repeat=4):
        r = int(x == u) * i**x * (-1) ** (y * v)
        s = i ** (y + v) * (-1) ** (x * u + y * v)
        t = int(y == v) * i ** (x + y + u) * (-1) ** (x * u)
        assert sp.expand(alpha * r + beta * s + gamma * t - z ** (x + y + u + v)) == 0
    check_bells(z)


def check_bells(z):
    # Index by the signs of XX and YY. The Bell labels a,b give XX and ZZ.
    factors = {}
    for a, b in product((0, 1), repeat=2):
        x, w = (-1) ** a, (-1) ** b
        factors[x, -x * w] = z**b + x * z ** (2 - b)
    assert factors == {
        (1, 1): 2 * z, (1, -1): 1 + z**2, (-1, 1): 1 - z**2, (-1, -1): 0
    }

    # Two Bell pairs in odd total parity. Each choice of two fixed plus
    # signs admits exactly two sectors, indexed by the lone minus sign.
    types = {}
    for left, right in product(factors, repeat=2):
        signs = left + right
        if signs.count(-1) % 2 == 0:
            continue
        value = factors[left] * factors[right]
        if signs.count(-1) == 3:
            assert value == 0
            continue
        i = signs.index(-1)
        types[i] = -1 if i % 2 == 0 else 1
        assert value == 2 * z * (1 + types[i] * z**2)
    assert sorted(types.values()) == [-1, -1, 1, 1]
    endpoints = [sorted(set(types) - set(pair)) for pair in combinations(range(4), 2)]
    assert sorted(endpoints) == [list(pair) for pair in combinations(range(4), 2)]
    assert sum(types[i] != types[j] for i, j in endpoints) == 4

    # Projective action of the ratio of the two factors.
    i, y = sp.I, sp.conjugate(z)
    u, v = sp.symbols("u v")
    ratio = (1 + i) * (1 + y) / 2
    assert sp.expand((1 - z**2) * ratio - (1 + z**2)) == 0
    assert sp.expand(z * (y + 1 - i)) == 1
    assert sp.expand((1 + y) * (u * y + v) - (v + i * u) * y - (v - i * u)) == 0


def check_counts():
    # Coefficients in the two complementary-purity identities.
    def count(s, w):
        return comb(5 - w, s - w) if w <= s else 0

    def purity(s, w):
        return 2 ** (5 - 2 * s) * count(s, w) - count(5 - s, w)

    assert [purity(1, w) - 2 * purity(2, w) for w in range(6)] == [15, 0, -1, 0, -1, 0]
    assert max(comb(5, 2), 3 + 3 * comb(3, 2)) < 15

    # Minimum sum of the numbers of shared nonidentity checks over pairs.
    def excess(n, k):
        return ((1 << (n - 2)) * k + k - 2) // (k - 1) - comb(k, 2)

    assert min(excess(7, k) for k in range(2, 9)) == 9
    assert excess(6, 6) == 5
    assert min(excess(5, k) for k in range(2, 5)) == 5


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    check_state()
    check_counts()
    print("Target ray, four-copy identity, Bell factors and integer bounds checked.", flush=True)
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "verify"
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++20", "-O3", "-UNDEBUG",
             str(SOURCE), "-o", str(binary)],
            cwd=work,
            check=True,
        )
        result = subprocess.run(
            [str(binary)], cwd=work, text=True, stdout=subprocess.PIPE, check=True
        )
        print(result.stdout, end="", flush=True)
        if result.stdout.splitlines()[-1:] != ["All exclusions completed."]:
            raise RuntimeError("Incomplete computation.")
    print("CERTIFIED chi(qubit_T^7) >= 9")
    print("CERTIFIED chi(qubit_T^8) >= 9")


if __name__ == "__main__":
    main()
