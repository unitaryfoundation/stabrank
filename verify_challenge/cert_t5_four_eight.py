"""Seven-column exclusion for four cubic-phase ququints.

Natsuki Yamaguchi (Copull) | https://copull.ai
https://github.com/copull-ai/proofs
"""

from itertools import combinations
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory


def check(ok, why):
    if not ok:
        raise ArithmeticError(why)


def graphs(n):
    """Triangle-free graphs, with vertices in descending degree order."""
    def rows(i, adj, cap):
        if i == n:
            yield adj
            return
        pool = [j for j in range(i + 1, n) if not adj[j] & adj[i]]
        low = adj[i].bit_count()
        for d in range(low, min(low + len(pool), cap) + 1):
            for new in combinations(pool, d - low):
                b = list(adj)
                for j in new:
                    b[i] |= 1 << j
                    b[j] |= 1 << i
                if all(x.bit_count() <= d for x in b[i + 1:]):
                    yield from rows(i + 1, tuple(b), d)
    yield from rows(0, (0,) * n, n - 1)


def positive(a):
    prev = 1
    for k in range(len(a)):
        z = a[k][k]
        if z <= 0:
            return False
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                num = a[i][j] * z - a[i][k] * a[k][j]
                a[i][j], rem = divmod(num, prev)
                check(rem == 0, "minor division")
        prev = z
    return True


def comparison(g, pairs, h):
    """After subtracting h/100 times the square on unpaired vertices."""
    n = len(g)

    def entry(i, j):
        if i >= n or j >= n:
            if i >= n and j >= n:
                return 10000 if i == j else -3000
            return -1100
        if i == j:
            return 7200 - h * (100 + 4 * g[i].bit_count())
        if g[i] >> j & 1:
            return -(2000 - 40 * h)
        common = (g[i] & g[j]).bit_count()
        return -abs(400 - 4 * h * common) if common else -900

    return [[entry(i, j) for j in range(n + pairs)] for i in range(n + pairs)]


def constants():
    # The metric on a pair has diagonal a/1000 and off-diagonal size 1/sqrt(5).
    a, r = 720, 448
    check(1000 - a == 7 * 40 and 40 * 25 == 1000, "target threshold")
    check(5 * r * r >= 1000**2 and 125 * 90**2 >= 1000**2, "root bounds")
    gap = a - r
    check(gap > 0 and 2 * 1000**3 <= 625 * gap * 110**2, "two small entries")
    # (a/1000 * (1+1/5) - 2/5) / (125 * ((a/1000)^2 - 1/5)).
    check((a * 6 - 2000) * 1000**3 <= 125 * (5 * a*a - 1000**2) * 110**2,
          "one large entry")
    check(2 * 110**2 * 1000 <= gap * 300**2, "pair against pair")
    check(positive([[2, 1], [1, 2]]) and not positive([[1, 1], [1, 1]]),
          "definiteness controls")


def gram_tests():
    constants()
    counts = []
    for pairs in range(4):
        count = 0
        for g in graphs(7 - 2 * pairs):
            check(all(not (u & g[j]) for u in g for j in range(len(g)) if u >> j & 1),
                  "found triangle")
            check(any(positive(comparison(g, pairs, h))
                      for h in (0, 25, 30, 40, 15, 35, 45, 50, 20, 10, 5)),
                  f"comparison failed for {g} and {pairs} pairs")
            count += 1
        counts.append(count)
    check(counts == [2202, 44, 3, 1], "graph coverage")
    print("Triangle-free graphs by number of isolated pairs", counts)


def main():
    source = (Path(__file__).resolve().parents[1] / "research" /
              "t5_four_eight" / "filters.c")
    with TemporaryDirectory() as work:
        exe = Path(work) / "filters"
        run(["cc", "-std=c99", "-pedantic-errors", "-O3", source, "-o", exe],
            check=True)
        result = run([exe], capture_output=True, check=True, text=True)
        check(result.stdout.endswith("Finite checks passed\n"), "projection replay")
        print(result.stdout, end="")
    gram_tests()
    print("CERTIFIED chi(T5^4) >= 8")


if __name__ == "__main__":
    main()
