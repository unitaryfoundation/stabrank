"""Exact checks on six-term T^5 bases arising from Bell postselection.

See t7_lower.md for the upstream replays, proof and scope. No input files needed.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import isqrt

import numpy as np


P = 998244353
IMAG = pow(3, (P - 1) // 4, P)
UNITS = [1, IMAG, P - 1, P - IMAG]
WEIGHT = [x.bit_count() for x in range(32)]
E, O = np.array(
    [[UNITS[w // 2] if w % 2 == i else 0 for w in WEIGHT] for i in range(2)],
    dtype=np.int64,
)


def require(test, msg):
    if not test:
        raise AssertionError(msg)


def check_constants():
    require(all(P % j for j in range(2, isqrt(P) + 1)), "field modulus")
    require(IMAG**2 % P == P - 1 and P > 8**8, "Gaussian reduction")
    require(6 * (P - 1)**2 < 2**63, "matrix product overflow")
    for cap, limit in [(4, 68), (2, 58)]:
        largest = max(56 + (u - v)**2 - u - v for u, v in product(range(cap + 1), repeat=2))
        require(largest == limit, "overlap count")
        h = 0 if cap == 4 else 8
        require((1 - Fraction(h, 48))**2 > Fraction(3 * largest, 256), "Gram gap")
    # One deleted partner per fixed index can leave three full pairs.
    # The only equality patterns are pairs and singletons.
    for k in range(5):
        labels = list(range(k)) * 2 + list(range(k, 8 - k))
        for a in range(8):
            choices = 0
            for b in range(8):
                if a != b:
                    left = Counter(labels[i] for i in range(8) if i not in (a, b))
                    choices += sorted(left.values()) == [2, 2, 2]
            require(choices <= 1, "multiple partners")


def rays():
    """Seven permutation-invariant seeds, each followed by all 32 local C masks."""
    columns = []
    for kind in range(7):
        seed = []
        for w in WEIGHT:
            if kind == 0:
                e = 0 if w == 0 else None
            elif kind <= 2:
                e = {0: 0, 5: 2 * (kind - 1)}.get(w)
            else:
                e = (kind >= 5) * w * (w - 1) + (1 - kind % 2) * 2 * w
            seed.append(e)
        for mask in range(32):
            column = np.zeros(32, dtype=np.int64)
            for x, e in enumerate(seed):
                if e is not None:
                    column[x ^ mask] = UNITS[(e - WEIGHT[x & mask]) % 4]
            columns.append(column)
    return np.array(columns)


def reduce_rows(rows):
    """RREF and pivot columns over F_P. State vectors are stored as rows."""
    a = np.array(rows, dtype=np.int64)
    pivots = []
    for j in range(32):
        i = len(pivots)
        if i == len(a):
            break
        hit = np.flatnonzero(a[i:, j])
        if len(hit):
            k = i + hit[0]
            a[[k, i]] = a[[i, k]]
            row = (a[i] * pow(int(a[i, j]), -1, P)) % P
            a = (a - a[:, j, None] * row) % P
            a[i] = row
            pivots.append(j)
    return a[:len(pivots)], pivots


def phase_code(v):
    """Test affine support and the phase polynomial, then normalize the ray."""
    idx = np.flatnonzero(v)
    if not len(idx):
        return None
    h = int(idx[0])
    phase = {}
    for x in idx:
        t = int(v[x])
        if t not in UNITS:
            return None
        phase[h ^ int(x)] = UNITS.index(t)
    space = [0]
    basis = []
    for x in phase:
        if x not in space:
            basis.append(x)
            space += [y ^ x for y in space]
    if len(space) != len(phase):
        return None
    linear = [phase[x] - phase[0] for x in basis]
    q = {(i, j): (phase[basis[i] ^ basis[j]] - phase[0] - linear[i] - linear[j]) % 4
         for i, j in combinations(range(len(basis)), 2)}
    if any(c % 2 for c in q.values()):
        return None
    for t, x in enumerate(space):
        e = sum(c for i, c in enumerate(linear) if t >> i & 1)
        e += sum(c for (i, j), c in q.items() if t >> i & t >> j & 1)
        if (phase[x] - phase[0] - e) % 4:
            return None
    return tuple((phase[x ^ h] - phase[0]) % 4 if x ^ h in phase else -1
                 for x in range(32))


@cache
def stabilizers(code):
    """Signed Pauli triples (X mask, Z mask, negative bit), including +I."""
    nonzero = [x for x, e in enumerate(code) if e >= 0]
    ans = set()
    for x, z in product(range(32), repeat=2):
        u = nonzero[0]
        e = (code[u] + WEIGHT[x & z] + 2 * WEIGHT[u & z] - code[u ^ x]) % 4
        if e % 2:
            continue
        if all(code[y ^ x] == (code[y] + WEIGHT[x & z] + 2 * WEIGHT[y & z] - e) % 4
               for y in nonzero):
            ans.add((x, z, e // 2))
    require(len(ans) == 32, "invalid stabilizer")
    return ans


def bad(check):
    """The opposite branch of this signed check has certified rank >= 5."""
    x, z, negative = check
    a, b = WEIGHT[x], WEIGHT[z & ~x]
    if b:
        return (a, b) in {(1, 1), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (4, 1)}
    return a in (2, 4) and bool(negative)


def compatible(g, h):
    shared = g & h
    return len(shared) <= 4 or (len(shared) == 8 and any((0, 31, t) in shared for t in (0, 1)))


@cache
def orderings(types):
    return [p for p in permutations(range(len(types))) if tuple(types[i] for i in p) == types]


@cache
def site_words(masks):
    return tuple(sorted(sum((x >> j & 1) << i for i, x in enumerate(masks)) for j in range(5)))


def canonical(indices):
    """Quotient unordered subsets by C masks and site permutations."""
    indices = sorted(indices)
    types = tuple(x // 32 for x in indices)
    masks = tuple(x % 32 for x in indices)
    words = min(site_words(tuple(masks[i] ^ masks[p[0]] for i in p)) for p in orderings(types))
    return tuple(32 * t + sum((y >> i & 1) << j for j, y in enumerate(words))
                 for i, t in enumerate(types))


def triples():
    # Sort types and set the first mask to zero. Each site now carries two bits.
    for types in combinations_with_replacement(range(7), 3):
        for sites in combinations_with_replacement(range(4), 5):
            a, b, c = [32 * t for t in types]
            b += sum((x & 1) << j for j, x in enumerate(sites))
            c += sum((x >> 1) << j for j, x in enumerate(sites))
            if len({a, b, c}) == 3 and canonical((a, b, c)) == (a, b, c):
                yield a, b, c


def five_sets(v):
    """Five-sets of quotient rank four, possibly dependent before projection."""
    inverse = cache(lambda x: pow(x, -1, P) if x else 0)
    seen = set()
    tested = 0
    for abc in triples():
        w, piv = reduce_rows([E, O, *v[list(abc)]])
        if len(piv) != 5:
            continue
        tested += 1
        r = (v - v[:, piv] @ w) % P
        lead = r[np.arange(len(r)), (r != 0).argmax(axis=1)]
        scale = np.array([inverse(int(x)) for x in lead], dtype=np.int64)
        r = (r * scale[:, None]) % P
        groups = defaultdict(list)
        common = []
        for i, row in enumerate(r):
            if lead[i]:
                groups[row.tobytes()].append(i)
            elif i not in abc:
                common.append(i)
        for g in groups.values():
            for d, e in combinations(g, 2):
                seen.add(canonical((*abc, d, e)))
            for d, e in product(g, common):
                seen.add(canonical((*abc, d, e)))
    require((tested, len(seen)) == (3190, 19968), "quotient search counts")
    print(f"Independent quotient triples {tested}, candidate five-sets {len(seen)}", flush=True)
    return sorted(seen)


PIVOT_ROWS = np.array([[0] * j + [1] + list(t) for j in range(6)
                       for t in product([0] + UNITS, repeat=5-j)], dtype=np.int64)


def valid_entries(y):
    return (y <= 1) | (y == IMAG) | (y == P - 1) | (y == P - IMAG)


def completions(w, basis, piv):
    """All stabilizer rays in the six-space outside the given base span."""
    # Check dense coordinates first to discard impossible pivot assignments early.
    order = np.argsort(-np.count_nonzero(w, axis=0))
    rows = PIVOT_ROWS
    for col in order[:6]:
        rows = rows[valid_entries((rows @ w[:, col]) % P)]
    samples = (rows @ w) % P
    for v in samples[np.all(valid_entries(samples), axis=1)]:
        residual = (v - v[piv] @ basis) % P
        if np.any(residual):
            code = phase_code(v)
            if code is not None:
                yield v, code, residual


def five(v, checks, ids):
    """One unrestricted ray. No compatibility assumption or cat bound here."""
    independent = outside = total = 0
    solutions = set()
    edges = Counter()
    for indices in five_sets(v):
        base = v[list(indices)]
        a, piv = reduce_rows(base)
        if len(piv) != 5:
            continue
        independent += 1
        w, p = reduce_rows([E, O, *base])
        require(len(p) == 6, "unexpected augmented rank")
        for _, code, _ in completions(w, a, piv):
            total += 1
            groups = [checks[i] for i in indices] + [stabilizers(code)]
            count = sum(not compatible(g, h) for g, h in combinations(groups, 2))
            require(count > 0, "compatible completion with five V rays")
            edges[count] += 1
            if code in ids:
                solutions.add(canonical((*indices, ids[code])))
            else:
                outside += 1
    require((independent, total, outside, len(solutions)) == (3758, 2428, 772, 287),
            "five-ray census counts")
    require(edges == {1: 42, 3: 2386}, "incompatible pairs")
    print(f"Independent five-sets {independent}, completions {total}, outside V {outside}, "
          f"all-V orbits {len(solutions)}, incompatible pair histogram {dict(edges)}", flush=True)


def sparse_triple(rows):
    return any(len(reduce_rows([E, O, *s])[1]) < 5 for s in combinations(rows, 3))


def check_exception(rows, groups):
    """Test all three- and four-subsets, including the two rays outside V."""
    require(not sparse_triple(rows), "unexpected three-term direction")
    require(sorted(sum(map(bad, g)) for g in groups) == [0, 0, 0, 0, 10, 12],
            "bad-check counts")
    pairs = []
    for i, j in combinations(range(6), 2):
        other = [x for k, x in enumerate(rows) if k not in (i, j)]
        if len(reduce_rows([E, O, *other])[1]) < 6:
            pairs.extend((i, j))
    require(sorted(pairs) == list(range(6)), "expected three disjoint proportional pairs")


def four(v, checks):
    """Two unrestricted rays, imposing compatibility on every pair."""
    neighbors = [{j for j, h in enumerate(checks) if compatible(g, h)} for g in checks]
    sets = set()
    for a, b, c in triples():
        if b in neighbors[a] and c in neighbors[a] & neighbors[b]:
            for d in neighbors[a] & neighbors[b] & neighbors[c]:
                sets.add(canonical((a, b, c, d)))
    require(len(sets) == 8661, "four-set count")
    dimensions = Counter()
    exceptions = []
    for indices in sorted(sets):
        base = v[list(indices)]
        a, piv = reduce_rows(base)
        require(len(piv) == 4, "dependent four-set")
        w, p = reduce_rows([E, O, *base])
        dimensions[len(p)] += 1
        if len(p) != 6:
            require(len(p) == 5 and sparse_triple(base), "unresolved deficient four-set")
            continue
        previous = []
        for col, code, r in completions(w, a, piv):
            g = stabilizers(code)
            if not all(compatible(g, checks[i]) for i in indices):
                continue
            for prev, h, other in previous:
                if compatible(g, h) and len(reduce_rows([prev, r])[1]) == 2:
                    check_exception([*base, col, other], [checks[i] for i in indices] + [g, h])
                    exceptions.append(indices)
            previous.append((r, g, col))
    require(dimensions == {5: 12, 6: 8649}, "augmented dimensions")
    require(len(set(exceptions)) == len(exceptions) == 8, "exception count")
    print(f"Compatible four-sets {len(sets)}, augmented dimensions {dict(dimensions)}")
    print("Eight compatible completions, each with three proportional pairs")
    for indices in exceptions:
        print(" ", indices)


def main():
    check_constants()
    require(PIVOT_ROWS.shape == (3906, 6), "pivot representatives")
    v = rays()
    ids = {phase_code(row): i for i, row in enumerate(v)}
    require(len(ids) == 224 and None not in ids, "wrong vocabulary size")
    checks = [stabilizers(code) for code in ids]
    require(all(not any(map(bad, g)) for g in checks), "bad check in vocabulary")
    five(v, checks, ids)
    four(v, checks)


if __name__ == "__main__":
    main()
