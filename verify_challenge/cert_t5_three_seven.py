"""Rebuild all projection and Gram tests for three cubic-phase ququints.

Natsuki Yamaguchi (Copull) | https://copull.ai
https://github.com/copull-ai/proofs
"""

from itertools import combinations, combinations_with_replacement
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory


def check(ok, why):
    if not ok:
        raise ArithmeticError(why)


def profiles():
    """Each of three directions can give a clique of size two or three."""
    vertices = range(6)
    groups = [()] + list(combinations(vertices, 2)) + list(combinations(vertices, 3))
    result = set()
    for edges in combinations_with_replacement(groups, 3):
        if any(len(set(a).intersection(b)) > 1 for a, b in combinations(edges, 2)):
            continue
        masks = [sum(1 << j for j, edge in enumerate(edges) if i in edge)
                 for i in vertices]
        result.add(tuple(sorted(masks)))
    return sorted(result)


def high_choices(masks):
    """Only a vertex in a single group may be aligned, at most one per group."""
    for choice in range(64):
        used = 0
        for i, mask in enumerate(masks):
            if choice >> i & 1:
                if mask.bit_count() != 1 or mask & used:
                    break
                used |= mask
        else:
            yield choice


def positive(a):
    """Leading principal minors by symmetric fraction-free elimination."""
    prev = 1
    for k in range(len(a)):
        pivot = a[k][k]
        if pivot <= 0:
            return False
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                num = pivot * a[i][j] - a[i][k] * a[k][j]
                a[i][j], rem = divmod(num, prev)
                check(rem == 0, "nonintegral elimination")
        prev = pivot
    return True


def gram_tests():
    masks_list = profiles()
    check(len(masks_list) == 32, "profiles")
    check(90**2 * 125 >= 1000**2 and 200 * 5 == 1000, "Gram bounds")
    check(269**2 * 500 >= 36 * 1000**2, "general score")
    check(245**2 * 100 >= 6 * 1000**2, "aligned score")
    check(110**2 * 500 >= 6 * 1000**2, "unaligned score")
    check(positive([[2, -1], [-1, 2]]) and not positive([[1, 1], [1, 1]]),
          "definiteness controls")
    count = 0
    for masks in masks_list:
        for choice in high_choices(masks):
            b = [269 if not x else 245 if choice >> i & 1 else 110
                 for i, x in enumerate(masks)]
            a = [[1000 * (1000 if i == j else -200 if x & y else -90)
                  - b[i] * b[j] for j, y in enumerate(masks)]
                 for i, x in enumerate(masks)]
            check(positive(a), "nonpositive comparison matrix")
            count += 1
    print(len(masks_list), "incidence profiles and", count, "definiteness checks")
    return count


def main():
    source = (Path(__file__).resolve().parents[1] / "research" /
              "t5_three_seven" / "projections.c")
    with TemporaryDirectory() as work:
        exe = Path(work) / "projections"
        run(["cc", "-std=c99", "-pedantic-errors", "-O3", source, "-o", exe],
            check=True)
        result = run([exe], capture_output=True, check=True, text=True)
        check(result.stdout.endswith("Finite checks passed\n"), "projection replay")
        print(result.stdout, end="")
    check(gram_tests() == 297, "Gram coverage")
    print("CERTIFIED chi(T5^3) >= 7")


if __name__ == "__main__":
    main()
