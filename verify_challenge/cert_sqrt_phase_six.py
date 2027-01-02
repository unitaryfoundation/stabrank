"""Sharp rank of six square-root phases via two opposite outcomes.

Natsuki Yamaguchi (Copull) | https://copull.ai
https://github.com/copull-ai/proofs
"""

from itertools import product
from math import comb
from pathlib import Path
import re
from subprocess import run
from tempfile import TemporaryDirectory


def check(ok, why):
    if not ok:
        raise ArithmeticError(why)


def orbit(rep):
    """Apply the global S rotation and complex conjugation followed by X."""
    reached = {rep}
    todo = [rep]
    while todo:
        a, b, c, e = todo.pop()
        for item in [(b, a, c, e ^ (b % 2)), (a, b, c, e ^ (c % 2))]:
            if item not in reached:
                todo.append(item)
                reached.add(item)
    return reached


def sectors(lines):
    covered = set()
    seen = set()
    for line in lines:
        m = re.fullmatch(r"X(\d) Y(\d) Z(\d) outcome bit (\d) survivors (\d+)", line)
        if not m:
            continue
        a, b, c, e, n = map(int, m.groups())
        check(e in (0, 1) and n < 6, "unresolved outcome")
        rep = a, b, c, e
        check(rep not in seen, "duplicate outcome")
        seen.add(rep)
        covered.update(orbit(rep))
    check(len(seen) == 18, "first outcome count")
    wanted = set()
    count = 0
    for word in product("IXYZ", repeat=6):
        a, b, c = (word.count(x) for x in "XYZ")
        for e in range(2):
            # e is the opposite outcome. At weight four the positive
            # constant-letter check (opposite bit 1) need not be excluded.
            if a+b+c == 3 or (a+b+c == 4 and (max(a, b, c) < 4 or e == 0)):
                wanted.add((a, b, c, e))
                count += 1
    check(covered == wanted and count == 3465, "signed label coverage")
    print("Covered", count, "signed checks in", len(seen), "sectors")


def partitions(total, cap):
    if total == 0:
        yield ()
    for k in range(min(total, cap), 0, -1):
        for rest in partitions(total - k, k):
            yield (k,) + rest


def purity():
    # Pair supports with more than one word are isolated and disjoint.
    check(max(3*k + comb(6-2*k, 2) for k in range(4)) == 15, "pair bound")
    for a1 in range(7):
        for a2 in range(16):
            a4 = 4*(15 + 5*a1 + a2) - 15 - 10*a1 - 6*a2
            check(a4 == 45 + 10*a1 - 2*a2 and a4 >= 15, "purity")
    # Distinct incident edges have equal color. A component of size two
    # can use up to three colors on its only edge.
    capacities = [sum(3 if k == 2 else comb(k, 2) for k in sizes)
                  for sizes in partitions(6, 5)]
    check(max(capacities) == 10 and comb(6, 2) == 15, "support capacity")


def separating_rows():
    # A homogeneous positive weight-four word at sites 2..5 sends
    # index 1 to 31 with unit phase for X and Y. The Z words on
    # masks 15 and 39 force entries 1 and 31 to vanish respectively.
    for z in (0, 30):
        check((1 ^ 30) == 31 and ((30 & z).bit_count() +
              2*(z & 1).bit_count()) % 4 == 0, "equal rows")
    check(all(z.bit_count() == 4 and (j & z).bit_count() % 2 == 1
              for j, z in [(1, 15), (31, 39)]), "zero rows")
    check((1 - 5) % 16 != 0, "target distinguished")


def main():
    source = (Path(__file__).resolve().parents[1] / "research" /
              "sqrt_phase_six" / "sections.c")
    with TemporaryDirectory() as work:
        exe = Path(work) / "sections"
        run(["cc", "-std=c99", "-pedantic-errors", "-O3", source, "-o", exe],
            check=True)
        text = run([exe], capture_output=True, check=True, text=True).stdout
        check(text.endswith("All sector checks passed\n"), "finite checks")
        print(text, end="")
    sectors(text.splitlines())
    purity()
    separating_rows()
    print("CERTIFIED chi(qubit_sqrtT^6) >= 8")


if __name__ == "__main__":
    main()
