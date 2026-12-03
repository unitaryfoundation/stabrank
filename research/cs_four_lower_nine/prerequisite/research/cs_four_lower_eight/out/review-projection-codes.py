"""Census all signed commuting pairs whose codespace restriction is Clifford-CS^(m-1).

Run python this_file.py --copies 4. Integer Pauli characteristic functions, no tolerance.
Reading or writing the project registry is outside this internal check.
"""

import argparse
from collections import Counter
from itertools import combinations_with_replacement, permutations, product
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from review_projection import CS, overlap, phase_action, symplectic


def perm_maps():
    def action(label, source):
        x, z = divmod(label, 4)
        return source ^ x, ((x & z).bit_count() + 2 * (source & z).bit_count()) % 4

    monomials = {}
    for p, s in product(range(16), (1, -1)):
        column = []
        for x in range(4):
            y, e = action(p, x)
            column.append((y, (e + 2 * (s < 0)) % 4))
        monomials[tuple(column)] = p, s
    maps = []
    for perm in permutations(range(4)):
        row = []
        for p in range(16):
            transformed = [None] * 4
            for old, x in enumerate(perm):
                new, e = action(p, old)
                y = perm[new]
                transformed[x] = y, (e + CS[y] - CS[new] - CS[x] + CS[old]) % 4
            row.append(monomials[tuple(transformed)])
        maps.append(row)
    return maps


def canonical_targets(maps):
    canonical = {}
    for a, b in product(range(16), repeat=2):
        # A choice of conjugating symmetry suffices; all choices preserve CS.
        canonical[a, b] = min((m[a][0], m[b][0], m[a][1], m[b][1]) for m in maps)
    reps = sorted({c[:2] for c in canonical.values()})
    assert len(reps) == 18
    return reps, canonical


def gf2_span(vectors):
    span = {0}
    for v in vectors:
        if v not in span:
            span.update([w ^ v for w in span])
    return span


def physically_factors(labels, signed_values, den, m, mask):
    nblocks = m - 1
    heavy = {int(v) for v in labels[2 * abs(signed_values) == den]}
    values = dict(zip(map(int, labels), map(int, signed_values)))

    def symp(u, v):
        return ((((u >> 2) & v) ^ ((v >> 2) & u)) & mask).bit_count() % 2

    pieces = []
    while heavy:
        work = [heavy.pop()]
        comp = set(work)
        while work:
            new = [v for v in heavy if symp(work[-1], v)]
            work.pop()
            heavy.difference_update(new)
            work.extend(new)
            comp.update(new)
        if len(comp) != 12:
            return False
        plane = gf2_span(comp)
        if len(plane) != 16:
            return False
        null = plane - {0} - comp
        if any(values[v] for v in null) or any(symp(u, v) for u in null for v in null):
            return False
        if any(all(not symp(u, v) for v in plane) for u in plane - {0}):
            return False
        pieces.append(plane)
    return len(pieces) == nblocks and len(gf2_span(set().union(*pieces))) == 16 ** nblocks


def census(m):
    started = time.monotonic()
    maps = perm_maps()
    reps, canonical = canonical_targets(maps)
    size = 16 ** m
    mask = sum(3 << (4 * j) for j in range(m))
    all_labels = np.arange(size, dtype=np.int32)
    pop = np.array([j.bit_count() for j in range(size)], dtype=np.int16)
    y = pop[all_labels & (all_labels >> 2) & mask]
    twice_expect = []
    for p in range(16):
        re, im = overlap(CS, phase_action(p, CS))
        assert im == 0 and re % 2 == 0
        twice_expect.append(re // 2)
    local = np.array(twice_expect, dtype=np.int16)
    exp = np.ones(size, dtype=np.int16)
    for j in range(m):
        exp *= local[(all_labels >> (4 * j)) & 15]

    def symp_batch(p):
        return pop[(((all_labels >> 2) & p) ^ ((p >> 2) & all_labels)) & mask] % 2

    def signed_action(p, q):
        product_phase = (y[q] + y[p] - y[q ^ p] + 2 * pop[q & (p >> 2) & mask]) % 4
        assert np.all(product_phase % 2 == 0)
        return (1 - product_phase) * exp[q ^ p]

    counts = Counter()
    records = []
    for pairs in combinations_with_replacement(reps, m):
        if sum(symplectic(a, b) for a, b in pairs) % 2:
            continue
        p = sum(a << (4 * j) for j, (a, b) in enumerate(pairs))
        r = sum(b << (4 * j) for j, (a, b) in enumerate(pairs))
        d = p ^ r
        if not p or not r or not d:
            continue
        counts["unsigned_representatives"] += 1
        q = all_labels[(symp_batch(p) == 0) & (symp_batch(r) == 0) &
                       (all_labels < (all_labels ^ p)) & (all_labels < (all_labels ^ r)) &
                       (all_labels < (all_labels ^ d))]
        assert len(q) == 16 ** (m - 1) and q[0] == 0
        product_phase = int((y[p] + y[r] - y[d] + 2 * pop[p & (r >> 2) & mask]) % 4)
        assert product_phase % 2 == 0
        f0 = exp[q]
        f1, f2, f3 = signed_action(p, q), signed_action(r, q), signed_action(d, q) * (1 - product_phase)
        passed = []
        for s, t in product((1, -1), repeat=2):
            counts["signed_representatives"] += 1
            f = f0 + s * f1 + t * f2 + s * t * f3
            den = int(f[0])
            if den == 0:
                counts["zero_probability"] += 1
                continue
            assert den > 0
            if den % (2 ** (m - 1)) or np.count_nonzero(abs(f) * 2 == den) != 12 * (m - 1):
                continue
            # All nonzero absolute expectations are 2^-k with binomial
            # multiplicities. This is an inexpensive necessary condition.
            import math
            if any(np.count_nonzero(abs(f) * (1 << k) == den) != math.comb(m - 1, k) * 12 ** k
                   for k in range(m)) or np.count_nonzero(f) != 13 ** (m - 1):
                continue
            counts["spectrum_matches"] += 1
            if physically_factors(q, f, den, m, mask):
                counts["clifford_matches"] += 1
                passed.append([s, t])
        if passed:
            records.append([pairs, passed])
    # Controls at each available size: remove both bits from one copy, or
    # remove one Z bit from each of two copies, leaving fewer than m-1 CS.
    def test_physical(pairs, s, t):
        targets = []
        for pair in pairs:
            a, b, sign_a, sign_b = canonical[pair]
            s, t = s * sign_a, t * sign_b
            targets.append((a, b))
        desired = sorted(targets)
        return any(list(pairs) == desired and [s, t] in signs for pairs, signs in records)

    positive = [(1, 2)] + [(0, 0)] * (m - 1)
    negative = [(1, 0), (0, 1)] + [(0, 0)] * (m - 2)
    assert all(test_physical(positive, s, t) for s, t in product((1, -1), repeat=2))
    assert not any(test_physical(negative, s, t) for s, t in product((1, -1), repeat=2))
    return {
        "m": m, "method": "ordered Hermitian Pauli pair; target-fixing permutations per block; exact characteristic function",
        "local_pair_canonicalization": [canonical[divmod(x, 16)] for x in range(256)],
        "counts": dict(counts), "controls": {"one_copy_discarded": True, "two_separate_bits": False},
        "matching_representatives": records, "seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--copies", type=int, choices=(2, 3, 4), required=True)
    args = parser.parse_args()
    result = census(args.copies)
    output = HERE / f"review-projection-codes-m{args.copies}.json"
    output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(json.dumps({"m": result["m"], "counts": result["counts"], "seconds": result["seconds"]}))
