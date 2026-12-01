"""Glue exact optimal two-copy decompositions across four computational outcomes.

Input uses the unnormalized state in lexicographic coordinates. Phases are
integers modulo four, and -1 denotes an absent amplitude. Only the standard
library is needed.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
from math import lcm
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[1] / "out"
UNITS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def rotate(z, phase):
    a, b = z
    return ((a, b), (-b, a), (-a, -b), (b, -a))[phase % 4]


def input_rays():
    data = json.loads((OUTPUT / "double_triples_full.json").read_text())
    terms = [group["terms"] for group in data["decompositions"]]
    scale = lcm(*(s["coefficient_gaussian_rational"][2] for g in terms for s in g))
    rays = []
    seen = set()
    for group in terms:
        assert len(group) == 3
        total = [[0, 0] for _ in range(16)]
        for term in group:
            a, b, d = term["coefficient_gaussian_rational"]
            coefficient = (a * (scale // d), b * (scale // d))
            common = max(rotate(coefficient, j) for j in range(4))
            shift = next(j for j in range(4) if rotate(common, j) == coefficient)
            phases = tuple(-1 if e is None else (e + shift) % 4 for e in term["phase_exponents"])
            raw = tuple(term["phase_exponents"])
            assert raw not in seen
            seen.add(raw)
            rays.append((common, phases))
            for x, e in enumerate(phases):
                if e >= 0:
                    re, im = rotate(common, e)
                    total[x][0] += re
                    total[x][1] += im
        expected = [rotate((scale, 0), int(x // 4 == 3) + int(x % 4 == 3)) for x in range(16)]
        assert [tuple(v) for v in total] == expected
    assert len(rays) == 48
    return rays


@lru_cache(maxsize=None)
def affine_coordinates(support):
    if len(support) & (len(support) - 1):
        return None
    origin = support[0]
    points = [origin]
    known = {origin}
    for x in support:
        if x in known:
            continue
        new = [y ^ x ^ origin for y in points]
        points.extend(new)
        known.update(new)
        if len(points) > len(support):
            return None
    return points if known == set(support) else None


def is_stabilizer(phases):
    points = affine_coordinates(tuple(i for i, e in enumerate(phases) if e >= 0))
    if points is None:
        return False
    k = len(points).bit_length() - 1
    constant = phases[points[0]]
    # Grow the quadratic phase table one basis direction at a time. Its first
    # derivative in any new direction is a constant plus an even linear form.
    for j in range(k):
        step = 1 << j
        linear = (phases[points[step]] - constant) % 4
        signs = 0
        for i in range(j):
            at = 1 << i
            d = (phases[points[at | step]] - phases[points[at]] - linear) % 4
            if d % 2:
                return False
            if d == 2:
                signs |= at
        for at in range(step):
            difference = phases[points[at | step]] - phases[points[at]] - linear
            if (difference - 2 * (at & signs).bit_count()) % 4:
                return False
    return True


def block_is_stabilizer(rays, assignments, target_phase):
    common = rays[assignments[0][1]][0]
    phases = [-1] * 64
    for z, term in assignments:
        base, exponents = rays[term]
        if base != common:
            return False
        for x, e in enumerate(exponents):
            if e >= 0:
                phases[16 * z + x] = (e + target_phase[z]) % 4
    return is_stabilizer(phases)


def has_matching(points, neighbours):
    if points == 0:
        return True
    first = points & -points
    remaining = points ^ first
    partners = neighbours[first.bit_length() - 1] & remaining
    while partners:
        partner = partners & -partners
        if has_matching(remaining ^ partner, neighbours):
            return True
        partners ^= partner
    return False


def covers_five(quads, edges):
    all_slots = (1 << 12) - 1
    for a, b in combinations(quads, 2):
        if a & b:
            continue
        remaining = all_slots ^ (a | b)
        if any(e & remaining == e for e in edges):
            return True
    neighbours = [0] * 12
    for e in edges:
        low = e & -e
        high = e ^ low
        neighbours[low.bit_length() - 1] |= high
        neighbours[high.bit_length() - 1] |= low
    return any(has_matching(all_slots ^ q, neighbours) for q in quads)


def main():
    rays = input_rays()
    phase = (0, 0, 0, 1)
    # With |++> on the measured copy, each term of a two-copy triple extends
    # over all four outcomes. With CS, two disjoint two-outcome lines per
    # term give a known six-term solution whose every slice has three terms.
    for term in range(3):
        assert block_is_stabilizer(rays, [(z, term) for z in range(4)], (0, 0, 0, 0))
        assert not block_is_stabilizer(rays, [(z, term) for z in range(4)], phase)
        for a, b in ((0, 1), (2, 3)):
            assert block_is_stabilizer(rays, [(a, term), (b, term)], phase)
    assert is_stabilizer([0, 0, 0, 2]) and not is_stabilizer([0, 0, 0, 1])
    assert not is_stabilizer([0, 0, 0, 0, 0, 0, 0, 2])
    assert not is_stabilizer([1, 1, 1, -1])
    pair = {}
    edge_slots = defaultdict(list)
    for a, b in combinations(range(4), 2):
        partners = [set() for _ in rays]
        for i in range(48):
            for j in range(48):
                if block_is_stabilizer(rays, [(a, i), (b, j)], phase):
                    partners[i].add(j)
                    edge_slots[a, b, i // 3, j // 3].append((1 << (3*a+i%3)) | (1 << (3*b+j%3)))
        pair[a, b] = partners
    # Projecting one stabilizer onto any affine pair of outcomes must give a
    # stabilizer. This discards tuples before checking the full four-fibre ray.
    quad_slots = defaultdict(list)
    checked_quads = 0
    for i in range(48):
        for j in pair[0, 1][i]:
            for k in pair[0, 2][i] & pair[1, 2][j]:
                for l in pair[0, 3][i] & pair[1, 3][j] & pair[2, 3][k]:
                    terms = (i, j, k, l)
                    checked_quads += 1
                    if block_is_stabilizer(rays, list(enumerate(terms)), phase):
                        assignment = tuple(t // 3 for t in terms)
                        quad_slots[assignment].append(sum(1 << (3*z+t%3) for z, t in enumerate(terms)))
    hits = []
    for assignment, quads in quad_slots.items():
        edges = [e for a, b in combinations(range(4), 2)
                 for e in edge_slots[a, b, assignment[a], assignment[b]]]
        if covers_five(quads, edges):
            hits.append(assignment)
    print(json.dumps({
        "triple_choices_per_fibre": 16, "fibre_assignments": 16**4,
        "allowed_two_fibre_blocks": sum(len(v) for v in edge_slots.values()),
        "pair_compatible_four_fibre_blocks_tested": checked_quads,
        "allowed_four_fibre_blocks": sum(len(v) for v in quad_slots.values()),
        "assignments_with_four_fibre_block": len(quad_slots),
        "quads_per_assignment": dict(sorted(Counter(map(len, quad_slots.values())).items())),
        "five_term_assignments": hits,
        "controls": ["three terms with a stabilizer measured copy", "six terms with four optimal CS slices"]
    }, indent=2))


if __name__ == "__main__":
    main()
