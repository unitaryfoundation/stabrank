"""Stage 2 field/polarity, 30-class classification, symmetries, dependent-flip & boundary checks."""
from __future__ import annotations

from collections import Counter
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import factorial, prod
from pathlib import Path


def mul_f8(a: int, b: int) -> int:
    r = 0
    for _ in range(3):
        if b & 1:
            r ^= a
        a = (a << 1) ^ (11 if a & 4 else 0)
        b >>= 1
    return r


def tr_f8(a: int) -> int:
    s = mul_f8(a, a)
    return a ^ s ^ mul_f8(s, s)


def dot(a: int, b: int) -> int:
    return (a & b).bit_count() & 1


def rank_f2(rows) -> int:
    pivots = {}
    for v in rows:
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if v:
            pivots[v.bit_length()] = v
    return len(pivots)


def comm(a: int, b: int) -> int:
    return dot(a, b >> 3) ^ dot(a >> 3, b)


def sign_ccz(x: int) -> int:
    return 1 - 2 * (x == 0)


def phase(p: int) -> int:
    return dot(p & 7, p >> 3)


def run_field_checks():
    """Verify local expectation support, F_8 trace Fourier transform, and polar rank distributions."""
    labels = []
    for p in range(1, 64):
        x, z = p & 7, p >> 3
        e = sum(sign_ccz(t) * sign_ccz(t ^ x) * (-1) ** dot(t, z) for t in range(8))
        assert abs(e) == 4 * (x != 0 and not dot(x, z))
        if e:
            labels.append(p)
    seen = {labels[0]}
    while True:
        new = seen | {q for q in labels if any(comm(p, q) for p in seen)}
        if new == seen:
            break
        seen = new
    assert len(seen) == len(labels) == 28 and rank_f2(labels) == 6
    assert [p for p in range(64) if all(not comm(p, q) for q in labels)] == [0]

    assert all(tr_f8(a) in (0, 1) for a in range(8))
    assert sorted(mul_f8(2, a) for a in range(8)) == list(range(8))
    assert all(mul_f8(5, mul_f8(2, a)) == a for a in range(8))
    ft = [sum(sign_ccz(x) * (-1) ** tr_f8(mul_f8(x, y)) for x in range(8)) for y in range(8)]
    assert ft == [6] + [-2] * 7
    assert all(
        tr_f8(mul_f8(mul_f8(2, x), mul_f8(5, y))) == tr_f8(mul_f8(x, y))
        for x, y in product(range(8), repeat=2)
    )
    for inv in range(4):
        w = [(1, -2)] * (3 - inv) + [(-1, 4)] * inv
        coeff = [prod(w[i][(s >> i) & 1] for i in range(3)) for s in range(8)]
        assert all(coeff)

    def cubic(fn):
        v = [fn(i & 7, (i >> 3) & 7, i >> 6) for i in range(512)]
        b = [1 << i for i in range(9)]
        d = Counter()
        for a in range(512):
            u = [w ^ v[i ^ a] for i, w in enumerate(v)]
            rows = [sum((u[0] ^ u[i] ^ u[j] ^ u[i ^ j]) * j for j in b) for i in b]
            d[rank_f2(rows)] += 1
        return dict(sorted(d.items()))

    assert cubic(lambda a, b, c: int((a == 7) ^ (b == 7) ^ (c == 7))) == {0: 1, 2: 21, 4: 147, 6: 343}
    assert cubic(lambda a, b, c: tr_f8(mul_f8(mul_f8(a, b), c))) == {0: 1, 6: 511}
    assert all(
        prod(1 - 2 * (a == 7) for a in v)
        == sum(prod(-2 * (a == 7) if (s >> i) & 1 else 1 for i, a in enumerate(v)) for s in range(8))
        for v in product(range(8), repeat=3)
    )


# --- Local affine group (1,344 maps) & 30 canonical independent classes ---
@cache
def imgs():
    out = []
    for b, c, d in permutations(range(1, 8), 3):
        if b ^ c == d:
            continue
        for a in range(8):
            out.append(tuple(a ^ (b * (i & 1)) ^ (c * ((i >> 1) & 1)) ^ (d * ((i >> 2) & 1)) for i in range(8)))
    assert len(out) == 1344
    return tuple(out)


def image(g, p: int) -> int:
    x, z = p & 7, p >> 3
    y = g[x] ^ g[0]
    t = [0] * 8
    for i, j in enumerate(g):
        t[j] = int(i == 0) ^ int((i ^ x) == 0) ^ int(j == 0) ^ int((j ^ y) == 0) ^ dot(i, z)
    r = sum((t[j] ^ t[0]) * j for j in (1, 2, 4))
    assert dot(x, z) == dot(y, r)
    assert all(t[j] == t[0] ^ dot(j, r) for j in range(8))
    return y + 8 * r + 64 * t[0]


@cache
def local_lookup():
    gens = [
        g
        for g in imgs()
        if g[0] in (0, 1, 2, 4)
        and (
            (g[0] and all(g[i] == i ^ g[0] for i in range(8)))
            or (not g[0] and sum(g[i] != i for i in (1, 2, 4)) == 1)
        )
    ]
    tables = [[image(g, p) for p in range(64)] for g in gens]
    lookup = {}
    for i in range(64):
        for j in range(64):
            if (i, j) in lookup:
                continue
            order = [(i, j, 0)]
            seen = set(order)
            for a, b, x in order:
                for table in tables:
                    u, v = table[a], table[b]
                    w = (u % 64, v % 64, x ^ (u >> 6) ^ ((v >> 6) * 2))
                    if w not in seen:
                        seen.add(w)
                        order.append(w)
            for a, b, x in order:
                lookup.setdefault((a, b), [(i, j), set()])[1].add(x)
    assert len(lookup) == 64**2
    return lookup


def combine(s, t):
    power = 2 * (s[3] + t[3])
    row = []
    for a, b in zip(s, t):
        if len(row) == 3:
            break
        power += phase(a) + phase(b) + 2 * dot(a >> 3, b) - phase(a ^ b)
        row.append(a ^ b)
    assert power % 2 == 0
    return tuple(row) + ((power // 2) % 2,)


def canonical(s, t):
    L = local_lookup()
    out = []
    for p, q in permutations([s, t, combine(s, t)], 2):
        u = []
        vals = {p[-1] + 2 * q[-1]}
        for a, b in zip(p[:3], q[:3]):
            k, h = L[a, b]
            u.append(k)
            vals = {x ^ y for x in vals for y in h}
        out.append(tuple(sorted(u)) + (min(vals),))
    return min(out)


def independent(e) -> bool:
    a, b = e
    return bool((a & 7) and (b & 7) and ((a ^ b) & 7))


def decode(k):
    return tuple(a for a, _ in k[:3]) + (k[-1] & 1,), tuple(b for _, b in k[:3]) + (k[-1] >> 1,)


def class_args(k):
    a, b = decode(k)
    g = [i ^ ((i >> 1) & 1) for i in range(8)]
    rev = [(q & 7) == 3 for q in b[:3]]
    a, b = [
        tuple(image(g, p) if tr else p for p, tr in zip(w[:3], rev)) + (w[3],)
        for w in (a, b)
    ]
    assert all((p & 7) == 1 and (q & 7) == 2 for p, q in zip(a[:3], b[:3]))

    def pack(s):
        zs = sum((p >> 3) << (3 * i) for i, p in enumerate(s[:3]))
        return zs + 512 * (1 ^ s[3] ^ (sum(map(phase, s[:3])) // 2))

    return pack(a), pack(b)


@cache
def generate_classes():
    """Dynamically build the 30 canonical independent-flip classes as [(id, u, v, key), ...]."""
    L = local_lookup()
    labels = sorted({k for k, _ in L.values() if independent(k)})
    assert len(labels) == 8
    counts = Counter()
    for tri in combinations_with_replacement(labels, 3):
        if sum(comm(a, b) for a, b in tri) % 2:
            continue
        for s in range(4):
            k = canonical(*decode(tri + (s,)))
            counts[k] += 1
    assert len(counts) == 30
    result = []
    for i, k in enumerate(sorted(counts)):
        u, v = class_args(k)
        assert k == canonical(*decode(k))
        result.append((i, u, v, k))
    return tuple(result)


def class_profile(u: int, v: int) -> int:
    """Return the proof profile (0, 1, or 2) for a class (u, v) in the initial 26-class search."""
    if not dot(73, u) and not dot(146, v):
        return 2
    return 1 if u == 0 else 0


# --- Symmetry table writer (from sym.py) ---
@cache
def _transport(p: int, q: int, a: int, b: int):
    result = []
    for g in imgs():
        u = image(g, p)
        if u % 64 != a:
            continue
        v = image(g, q)
        if v % 64 != b:
            continue
        result.append((u >> 6, v >> 6, tuple(image(g, r) for r in range(64))))
    return tuple(result)


@cache
def sym_rows(u: int, v: int):
    def point(h, d):
        xyz = tuple(d + 8 * ((h >> i) & 7) for i in (0, 3, 6))
        return xyz + ((h >> 9) ^ 1 ^ (sum(map(phase, xyz)) // 2),)

    p, q = point(u, 1), point(v, 2)
    out = []
    for a, b in permutations((p, q, combine(p, q)), 2):
        for h in permutations(range(3)):
            for t in product(*(_transport(p[h[i]], q[h[i]], a[i], b[i]) for i in range(3))):
                if all((sum(c[d] for c in t) & 1) == (k[-1] ^ w[-1]) for d, k, w in ((0, p, a), (1, q, b))):
                    out.append((h, t))
    return tuple(out)


def write_sym_bin(u: int, v: int, dest: Path):
    if dest.exists():
        return
    with dest.open("wb") as out:
        for h, t in sym_rows(u, v):
            out.write(bytes(h))
            for _, _, k in t:
                out.write(bytes(k))


# --- Coverage, counting, patterns, dependent flips, boundary lemma ---
def run_cover_counts_patterns():
    """Verify cover.py, counts.py, and patterns.py directly against generated 30 classes."""
    classes = generate_classes()
    keys = [k for _, _, _, k in classes]
    real_four = {1, 6, 12, 20}
    initial_25 = set(range(30)) - ({0} | real_four)

    # cover.py: coverage
    forms = {}
    for g in imgs():
        for p in (1, 9):
            forms[(p, image(g, p))] = True
    assert sum(p == 1 for p, _ in forms) == 28
    assert sum(p == 9 for p, _ in forms) == 56
    odd_classes = {i for i, u, v, _ in classes if dot(u, 73) or dot(v, 146)}
    assert len(odd_classes) == 18 and odd_classes <= initial_25

    # cover.py: counting
    tested = 0
    for a, b, c, h in product(range(7), repeat=4):
        if a + b + c + h != 6 or max(a, b, c) > 2:
            continue
        assert (4 - a) * (4 - b) * (4 - c) > 4 * h
        tested += 1
    assert tested > 0
    for x in range(1, 8):
        for z in range(8):
            is_odd = dot(x, z)
            pairs = 0
            for i in range(8):
                j = i ^ x
                if i > j:
                    continue
                pairs += 1
                v, w = sign_ccz(i), sign_ccz(j)
                a, b = (-1) ** dot(j, z) * w, (-1) ** dot(i, z) * v
                if is_odd:
                    assert a * v + b * w == 0 and v * v + w * w == 2
                else:
                    assert a * v == b * w in (-1, 1)
            assert pairs == 4
    active = []
    for d in product(range(1, 4), repeat=3):
        if sum(1 << (3 - a) for a in d) >= 8:
            active.append(d)
            assert min(d) == 1 and sum(d) <= 5
    assert max(map(sum, active)) == 5
    assert (8 - 2) ** 2 > 32 and (8 - 1) ** 2 > 32

    # cover.py: cycle
    patterns_c = Counter()
    for u, v in product(range(8), repeat=2):
        q = [sign_ccz(t) * sign_ccz(t ^ u) * sign_ccz(t ^ v) * sign_ccz(t ^ u ^ v) for t in range(8)]
        j = sum(x for x in (1, 2, 4) if q[x] != q[0])
        assert q == [q[0] * (-1) ** dot(j, t) for t in range(8)]
        patterns_c[j] += 1
    assert len(patterns_c) == 8

    # counts.py: exact class multiplicities across the 30 independent classes
    L = local_lookup()
    freq = Counter(k for a, (k, _) in L.items() if independent(a))
    assert len(freq) == 8 and sum(freq.values()) == 7 * 6 * 8**2
    m = Counter()
    for blocks in product(freq, repeat=3):
        if sum(comm(a, b) for a, b in blocks) % 2:
            continue
        for signs in range(4):
            j = keys.index(canonical(*decode(blocks + (signs,))))
            m[j] += prod(freq[x] for x in blocks)
    odd_outcomes = 0
    for j, k in enumerate(keys):
        p, q = decode(k)
        labels = ["".join("Y" if phase(a) else "X" for a in r[:3]) for r in (p, q, combine(p, q))]
        assert m[j] % 6 == 0
        if any(x.count("Y") % 2 for x in labels):
            odd_outcomes += m[j] // 6
    allpairs = sum(m.values()) // 6
    assert allpairs == 2688**3 // 3 == 6473908224
    assert odd_outcomes * 4 == 3 * allpairs

    # patterns.py: all 877 signed joint orbits across all local flip dimensions
    def shape_of(triple):
        return tuple(sorted(2 if independent((a, b)) else int(bool((a | b) & 7)) for a, b in triple))

    sizes = Counter(k for k, _ in L.values())
    assert len(sizes) == 31
    weights = Counter()
    for tri in combinations_with_replacement(sorted(sizes), 3):
        if sum(comm(a, b) for a, b in tri) % 2:
            continue
        p_t, q_t = zip(*tri)
        if not any(p_t) or not any(q_t) or p_t == q_t:
            continue
        orders = 6 // prod(factorial(k) for k in Counter(tri).values())
        weight = orders * prod(sizes[x] for x in tri)
        for s in range(4):
            key = canonical(*decode(tri + (s,)))
            assert shape_of(key[:3]) == shape_of(tri)
            weights[key] += weight
    joint = Counter()
    for key, w in weights.items():
        assert w % 6 == 0
        joint[shape_of(key[:3])] += w // 6
    assert {k for k in weights if shape_of(k[:3]) == (2, 2, 2)} == set(keys)
    assert sum(joint.values()) == ((1 << 18) - 1) * ((1 << 17) - 2) * 4 // 6
    assert joint[(2, 2, 2)] == 6473908224
    assert len(weights) == 877
    return len(weights), joint[(2, 2, 2)]


def run_dependent_and_boundary():
    """Verify dependent.py (Section 10) and boundary.py (two-ray boundary lemma over F_2^6)."""
    # dependent.py
    total_xyy = 0
    for a, b, c in product(range(4), range(3), range(3)):
        m = 6 - a - b - c
        if m < 0:
            continue
        assert (4 - a) * (4 - b) * (4 - c) > 4 * m
        total_xyy += 1
    assert total_xyy > 0
    for u in range(64):
        vals = []
        for b in range(8):
            x = sum((((u >> (2 * j)) & 3) * 2 + ((b >> j) & 1)) << (3 * j) for j in range(3))
            ratio = prod(sign_ccz((x >> k) & 7) * sign_ccz(((x >> k) & 7) ^ 1) for k in (0, 3, 6))
            vals.append(ratio * (-1) ** dot(x, 72))
        assert sum(vals) == 0

    for d in (2, 3):
        pairs = list(combinations(range(d), 2))
        for mask in range(1, 1 << len(pairs)):
            values = set()
            for x, y in permutations(range(1, 1 << d), 2):
                values.add(
                    sum(
                        ((x >> i & 1) * (y >> j & 1) + (x >> j & 1) * (y >> i & 1))
                        for k, (i, j) in enumerate(pairs)
                        if (mask >> k) & 1
                    )
                    % 2
                )
            assert values == ({1} if d == 2 else {0, 1})

    f = [sign_ccz(i) for i in range(8)]
    pairs_1q = []
    for k in range(8):
        a = [2 * f[i] * (i == k) for i in range(8)]
        pairs_1q.append((a, [f[i] - a[i] for i in range(8)]))
    for z in range(1, 8):
        pairs_1q.append(tuple([f[i] if dot(i, z) == s else 0 for i in range(8)] for s in (0, 1)))

    def polar(x):
        t = next(i for i, w in enumerate(x) if w)
        offsets = [i ^ t for i, v in enumerate(x) if v]
        return tuple(sorted(offsets)), tuple(
            (x[t] * x[t ^ a] * x[t ^ b] * x[t ^ a ^ b]) < 0
            for a, b in product(sorted(offsets), repeat=2)
        )

    acts = [(a, b) for r in pairs_1q for a, b in permutations(r)]
    assert len({(polar(a), polar(b)) for a, b in acts}) == len(acts) == 30

    for a, b, c in product(range(1, 4), repeat=3):
        m = 6 - a - b - c
        if m < 0:
            continue
        s, t = 8 - b, 8 - c
        assert (s - 4) * (t - 4) > 2 * m and min(s, t) > 2 * m
    one = set()
    for p in product(range(1, 4), repeat=3):
        if sum(p) > 6:
            continue
        if any(1 + p[i] + sum(p[j] == 1 for j in range(3) if i != j) > 4 for i in range(3)):
            continue
        one.add(tuple(sorted(p)))
    assert one == {(1, 1, 1), (1, 2, 2), (2, 2, 2)}
    for a, b, c in product(range(3), repeat=3):
        m = 5 - a - b - c
        if m < 0:
            continue
        r, s, t = 4 - a, 8 - b, 8 - c
        assert min(r * s, r * t, s * t) > 4 * m
        if b == 1 and c >= 1:
            assert (8 - a - 4) * (8 - c - 4) > 2 * m and min(8 - a, 8 - c) > 2 * m
    assert 2 * 2 * 6 > 5 * 4 and 5 * 5 > 6 * 4
    for s in (0, 1):
        plane = [a for a in product(range(2), repeat=3) if sum(a) % 2 == s]
        for marks in product((-1, 0, 1), repeat=3):
            hits = [{i for i in range(3) if a[i] == marks[i]} for a in plane]
            if not all(hits):
                continue
            assert all({i} in hits for i in range(3))

    # boundary.py: all 26,387 affine flats of F_2^6
    def directions(cols=(0,)):
        yield cols
        for b in range(cols[-1] + 1, 64):
            if any((b ^ v) < b for v in cols):
                continue
            yield from directions(cols + tuple(b ^ x for x in cols))

    def flats():
        for s in directions():
            for t in range(64):
                if all(t <= (t ^ y) for y in s):
                    yield frozenset(t ^ y for y in s)

    ALL = frozenset(range(64))
    D = frozenset(x for x in ALL if (x & 7) and (x >> 3))
    L_axis = frozenset(range(1, 8))
    R_axis = frozenset(range(8, 64, 8))
    U_axes = L_axis | R_axis
    mons = [v for v in ALL if v.bit_count() <= 2]
    evals = [sum(1 << j for j, v in enumerate(mons) if (x & v) == v) for x in ALL]

    def system(fixed):
        piv = {}
        for j, v in fixed:
            h = evals[j]
            while h:
                b = h.bit_length() - 1
                if b not in piv:
                    piv[b] = (h, v)
                    break
                u, t = piv[b]
                h ^= u
                v ^= t
            if not h and v:
                return None
        ret = []
        for h in evals:
            v = 0
            while h:
                b = h.bit_length() - 1
                if b not in piv:
                    break
                u, t = piv[b]
                h ^= u
                v ^= t
            ret.append(None if h else v)
        return ret

    def invisible(s):
        w = system((x, 0) for x in D & s)
        return frozenset(x for x in s - D if w[x] is None)

    cases = Counter()
    spaces = Counter()

    def test_case(case, s, mask):
        m = len(mask & U_axes)
        cases[case, m] += 1
        assert m <= 7
        if m == 7:
            arm = (mask & U_axes) | {0}
            assert arm == L_axis | {0} or arm == R_axis | {0}
            assert arm <= s or not (arm & s)

    seen = set()
    for s in flats():
        assert s not in seen
        seen.add(s)
        spaces[len(s)] += 1
        if len(s) == 64:
            continue
        if len(s) == 32:
            test_case("partition", s, invisible(s) | invisible(ALL - s))
        if not (D & s):
            test_case("disjoint", s, s)
            continue
        q = system((x, int(x in s)) for x in D)
        if q is None:
            continue
        assert None not in q
        neq = frozenset(x for x in ALL if q[x] != (x in s))
        test_case("sign", s, neq | invisible(s))

    for k in range(7):
        num = prod(64 - (1 << j) for j in range(k))
        den = prod((1 << k) - (1 << j) for j in range(k))
        assert spaces[1 << k] == (64 >> k) * (num // den)
    return len(seen)
