"""Python stages for the exact chi(cat_10) >= 9 proof:
six-qubit optimal triples (with Appendix B facts 1-3), seven-qubit unshared
Gram determinants, ten-qubit commuting-pair representatives, Bell-projector
and coverage checks, 24 six-qubit real-Gram target checks, local rank-three
equivalence, and ordered projection / plane-orbit generation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, factorial, prod
from pathlib import Path
import sys


# ---- Exact Gaussian integer arithmetic (integer.py) ----

@dataclass(frozen=True, slots=True)
class G:
    real: int
    imag: int = 0

    def __add__(self, other):
        return G(self.real + other.real, self.imag + other.imag)

    __radd__ = __add__

    def __neg__(self):
        return G(-self.real, -self.imag)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        return G(
            self.real * other.real - self.imag * other.imag,
            self.real * other.imag + self.imag * other.real,
        )

    __rmul__ = __mul__

    def __bool__(self):
        return bool(self.real or self.imag)

    def __truediv__(self, divisor):
        assert not divisor.imag and self.real % divisor.real == self.imag % divisor.real == 0
        return G(self.real // divisor.real, self.imag // divisor.real)

    def conjugate(self):
        return G(self.real, -self.imag)

    def norm(self):
        return self.real ** 2 + self.imag ** 2


ROOTS = [G(1), G(0, 1), G(-1), G(0, -1)]
ZERO_T = (0, 0)
UNITS_T = ((1, 0), (0, 1), (-1, 0), (0, -1))


# ---- Sparse exact Gaussian-vector and stabilizer helpers ----

def _rot(v, k):
    x, y = v
    return ((x, y), (-y, x), (-x, -y), (y, -x))[k % 4]


def _mul_c(v, w):
    x, y = v
    a, b = w
    return x * a - y * b, x * b + y * a


def _scale_c(v, k):
    return v[0] * k, v[1] * k


def _sumv(*cols):
    v = {}
    for col in cols:
        for j, (x, y) in col.items():
            a, b = v.get(j, ZERO_T)
            v[j] = a + x, b + y
    return {j: z for j, z in v.items() if z != ZERO_T}


def _timesv(v, k):
    return {j: _scale_c(z, k) for j, z in v.items()}


def _norm_v(v):
    return sum(x * x + y * y for x, y in v.values())


def _pauli_v(v, p, n=10):
    x, z = abs(p) % (1 << n), abs(p) >> n
    phase = (x & z).bit_count() + 2 * (p < 0)
    return {j ^ x: _rot(c, phase + 2 * (j & z).bit_count()) for j, c in v.items()}


def _project_v(v, p, n=10):
    return _sumv(v, _pauli_v(v, p, n))


def _cat_v(n):
    return {j: UNITS_T[(j.bit_count() // 2) % 4] for j in range(1 << n) if not j.bit_count() % 2}


def _orth(p, q, n=10):
    x, y = abs(p), abs(q)
    return not ((x >> n & y) ^ (y >> n & x)).bit_count() % 2


def _independent(a):
    pivots = {}
    for x in a:
        while x and x.bit_length() in pivots:
            x ^= pivots[x.bit_length()]
        if not x:
            return False
        pivots[x.bit_length()] = x
    return True


def _affine_basis(support):
    base = min(support)
    offsets = {i ^ base for i in support}
    span, basis = {0}, []
    for x in sorted(offsets):
        if x not in span:
            basis.append(x)
            span |= {z ^ x for z in span}
            if not span <= offsets:
                return None
    return base, basis


def _is_stabilizer(v):
    """Exact affine-support and quadratic-phase stabilizer ray test."""
    if not v or len(v) & (len(v) - 1):
        return False
    res = _affine_basis(v)
    if res is None:
        return False
    j, basis = res
    phases = {_rot(v[j], k): k for k in range(4)}
    if ZERO_T in phases or any(w not in phases for w in v.values()):
        return False
    linear = [phases[v[j ^ a]] for a in basis]
    mask = [0] * len(basis)
    for b, a in combinations(range(len(basis)), 2):
        q = (phases[v[j ^ basis[a] ^ basis[b]]] - linear[a] - linear[b]) % 4
        if q % 2:
            return False
        if q:
            mask[a] |= 1 << b
    points = [(j, 0)]
    for h, a in enumerate(basis):
        new = []
        for i, (k, e) in enumerate(points):
            f = (e + linear[h] + 2 * (mask[h] & i).bit_count()) % 4
            if phases[v[k ^ a]] != f:
                return False
            new.append((k ^ a, f))
        points.extend(new)
    return True


def _unsigned_checks(v, n):
    """Return all unsigned Pauli labels P = x + (2^n)z such that P v = +/- v."""
    j = min(v)
    d = 1 << n
    out = set()
    for k in v:
        x = k ^ j
        constraints = {}
        for i in v:
            if (i ^ x) not in v:
                break
            a, b = _mul_c(v[i ^ x], v[j]), _mul_c(v[i], v[k])
            if a != b and a != _scale_c(b, -1):
                break
            t, s = i ^ j, int(a != b)
            while t and t.bit_length() in constraints:
                u, r = constraints[t.bit_length()]
                t, s = t ^ u, s ^ r
            if not t and s:
                break
            if t:
                constraints[t.bit_length()] = (t, s)
        else:
            for z in range(d):
                if all((z & u).bit_count() % 2 == r for u, r in constraints.values()):
                    out.add(x + d * z)
    return frozenset(out)


def _odd_part(h):
    assert h > 0
    while h % 2 == 0:
        h //= 2
    return h


def _odd_square_free(h):
    h = _odd_part(h)
    p = 3
    while p * p <= h:
        while h % (p * p) == 0:
            h //= p * p
        p += 2
    return h


def _dark_pair(space, both):
    """Find a site pair whose annihilating Bell projector(s) commute with space
    and have all three non-identity labels outside space."""
    for i, j in combinations(range(10), 2):
        mask = (1 << i) | (1 << j)

        def check(k):
            a = mask ^ (k << 10)
            b = a ^ (mask << 10)
            return all(x not in space and all(_orth(x, y) for y in space) for x in (a, b, a ^ b))

        if (all if both else any)(check(k) for k in (0, 1 << i)):
            return i, j
    return None


# ---- Six-qubit magic cat optimal triples (triple.py + optimal.py + Appendix B facts 1-3) ----

def _p(x):
    return x.bit_count() & 1


def _h(a):
    return ((a >> 5) & a).bit_count()


def _sym(a, b):
    return _p(((a >> 5) & b) ^ ((b >> 5) & a))


def _mul(a, b):
    return (-1) ** (((_h(a) + _h(b) - _h(a ^ b)) // 2 + _p((a >> 5) & b)) % 2)


def _use(v, t):
    x = t & 31
    y = t >> 5
    return [v[j ^ x] * ROOTS[(_h(t) + 2 * _p((j ^ x) & y)) % 4] for j in range(32)]


CAT6 = [ROOTS[((i.bit_count() + 1) // 2) % 4] for i in range(32)]


def _dot(x, y):
    return sum(a.conjugate() * b for a, b in zip(x, y))


def _mags():
    for a in range(1024):
        t = _dot(CAT6, _use(CAT6, a))
        assert t.imag == 0
        yield int(t.real)


def _spectrum(hist, norm_val):
    if not norm_val:
        return True
    m = hist.pop(norm_val)
    d = 16 // m
    if d <= 2:
        return True
    hist[0] -= 256 - d * 16
    for x in hist:
        assert hist[x] % m == 0
        hist[x] //= m
    hist = +hist
    vals = [*hist]
    for x, y in product(vals, repeat=2):
        for k in range(2):
            if k:
                fixed = Counter({0: d * d // 2 - 2 * d + 2})
                u = v = d * d // 4
                rem = 2 * d - 3
            else:
                fixed = Counter()
                u, v = (d - 1) * (d // 2 - 1), (d - 1) * (d // 2)
                rem = 2 * d - 2
            fixed[x] += u
            fixed[y] += v
            left = hist - fixed
            if sum(left.values()) != rem:
                continue
            if k:
                for a in left:
                    b = norm_val - a
                    if 8 * a * b != d * (x * x + y * y):
                        continue
                    test = Counter([abs(a - b)])
                    test[a] += d - 2
                    test[b] += d - 2
                    if test == left:
                        return True
            else:
                if any(q % (d - 1) for q in left.values()):
                    continue
                a, b = [mm for mm, z in left.items() for _ in range(z // (d - 1))]
                for r, s in product((a, -a), (b, -b)):
                    f = r + s - norm_val
                    if abs(f) == x and 4 * (r - f) * (s - f) == d * (f * f + y * y):
                        return True
    return False


def _allowed():
    E = list(_mags())
    for a in range(1, 1024):
        for s in (1, -1):
            H = Counter(
                abs(E[x] - s * _mul(x, a) * E[x ^ a])
                for x in range(1024)
                if x < x ^ a and not _sym(x, a)
            )
            if _spectrum(H, E[0] - s * E[a]):
                yield a, s


def _rays(A, g=((0, 1),), lo=1):
    if len(g) == 32:
        yield g
        return
    lim = 1 << (11 - (5 - (len(g).bit_length() - 1)))
    for a in range(lo, lim):
        if a not in A or any(_sym(a, b) or (a ^ b) < a for b, _ in g):
            continue
        for s in A[a]:
            q = tuple((a ^ b, s * t * _mul(a, b)) for b, t in g)
            if all(r in A and t in A[r] for r, t in q):
                yield from _rays(A, g + q, 1 << a.bit_length())


def _column(g):
    for u in range(32):
        v = [G(0)] * 32
        for a, s in g:
            v[u ^ (a & 31)] += s * ROOTS[(_h(a) + 2 * _p((a >> 5) & u)) % 4]
        if v[u]:
            return [e / v[u] for e in v]


def _det3(M):
    return sum(
        (-1) ** sum(a > b for k, a in enumerate(perm) for b in perm[k + 1:])
        * M[0][perm[0]] * M[1][perm[1]] * M[2][perm[2]]
        for perm in permutations(range(3))
    )


def run_six_site_triples():
    A = {}
    for x, y in _allowed():
        A.setdefault(x, []).append(y)
    V = [_column(g) for g in _rays(A)]
    assert len(V) == len(set(map(tuple, V))) == 3968

    E = list(_mags())
    for a, s in _allowed():
        assert any(
            abs(E[x] - s * _mul(x, a) * E[x ^ a]) not in (0, E[0] - s * E[a])
            for x in range(1024)
            if x < x ^ a and not _sym(x, a)
        )
    assert (100 - 3 * 21) ** 2 * 32 > 4 * 100 ** 2
    anchors = [i for i, v in enumerate(V) if 100 * _dot(v, CAT6).norm() > 21 * 32 * _dot(v, v).real]
    assert len(anchors) == 64
    mod = 65537

    def reduce(v):
        return [(int(x.real) + 256 * int(x.imag)) % mod for x in v]

    target = reduce(CAT6)
    Q = [[(b - v[0] * t) % mod for b, t in zip(v, target)] for v in map(reduce, V)]

    def normalize(v):
        k = next(i for i, x in enumerate(v) if x)
        z = pow(v[k], -1, mod)
        return k, tuple((x * z) % mod for x in v)

    seen = set()
    for i in anchors:
        k, Arow = normalize(Q[i])
        table = {}
        for j, v in enumerate(Q):
            if i == j:
                continue
            w = [(u - v[k] * t) % mod for u, t in zip(v, Arow)]
            if not any(w):
                continue
            key = normalize(w)[1]
            for l in table.get(key, []):
                seen.add(tuple(sorted((i, j, l))))
            table.setdefault(key, []).append(j)

    stats = Counter()
    used_rays = set()
    weighted_vectors = []
    cat6_4 = {j: (4 * c.real, 4 * c.imag) for j, c in enumerate(CAT6)}
    for I in sorted(seen):
        W = [V[i] for i in I]
        GM = [[_dot(v, u) for u in W] for v in W]
        det = _det3(GM)
        if not det:
            continue
        coeff = [
            _det3([[g if j != r else _dot(v, CAT6) for j, g in enumerate(row)] for row, v in zip(GM, W)])
            for r in range(3)
        ]
        if any(sum(x * y for x, y in zip(coeff, C)) != det * t for C, t in zip(zip(*W), CAT6)):
            continue
        assert all(coeff)
        H = [[c.conjugate() * d * e for e, d in zip(row, coeff)] for row, c in zip(GM, coeff)]
        exact = []
        for row in H:
            for x in row:
                assert x.imag == 0 and x.real % det.norm() == 0
                exact.append(x.real // det.norm())
        stats[tuple(sorted(exact))] += 1
        det_norm = det.norm()
        det_conj = det.conjugate()
        triple_cols = []
        for c, v in zip(coeff, W):
            used_rays.add(tuple(v))
            c4 = G(4) * c * det_conj
            assert c4.real % det_norm == 0 and c4.imag % det_norm == 0
            w_scale = G(c4.real // det_norm, c4.imag // det_norm)
            col = {}
            for j, entry in enumerate(v):
                if entry:
                    prod_e = w_scale * entry
                    col[j] = (prod_e.real, prod_e.imag)
            assert _is_stabilizer(col)
            triple_cols.append(col)
        assert _sumv(*triple_cols) == cat6_4
        assert sorted(map(_norm_v, triple_cols)) == [128, 256, 256]
        assert sorted(map(len, triple_cols)) == [2, 32, 32]
        weighted_vectors.extend(triple_cols)

    assert stats == {(-2, -2, -2, -2, 0, 0, 8, 16, 16): 16}
    assert len(used_rays) == 48 and len(weighted_vectors) == 48
    for k in (1, 3):
        assert not used_rays & {tuple(x * ROOTS[k * (j.bit_count() % 2)] for j, x in enumerate(v)) for v in used_rays}

    # Appendix B, Facts 1-3 on both b_+ (m=0) and b_- (m=1).
    bases = [defaultdict(list), defaultdict(list)]
    for m in (0, 1):
        vecs = [
            {j: _rot(z, -m * (j.bit_count() % 2)) for j, z in w.items()}
            for w in weighted_vectors
        ]
        # Fact 1: all 48 rays are distinct.
        norm_rays = {
            tuple((j, _mul_c(z, (v[min(v)][0], -v[min(v)][1]))) for j, z in sorted(v.items()))
            for v in vecs
        }
        assert len(norm_rays) == 48
        # Fact 2: all 1,128 weighted differences.
        hits = Counter()
        for i, j in combinations(range(48), 2):
            a, b = vecs[i], vecs[j]
            diff = _sumv(a, _timesv(b, -1))
            if _is_stabilizer(diff):
                assert i // 3 != j // 3 and len(a) == len(b) and _norm_v(diff) == 256
                hits[len(a)] += 1
        assert hits == {32: 240, 2: 120}
        # Fact 3: unsigned stabilizer groups (32 distinct full-support, 1 shared sparse).
        for v in vecs:
            g = _unsigned_checks(v, 5)
            assert len(g) == 32
            bases[m][g].append(len(v))
        assert Counter(tuple(t) for t in bases[m].values()) == {(32,): 32, (2,) * 16: 1}
    assert not (bases[0].keys() & bases[1].keys())


# ---- Seven-qubit unshared quartet Gram determinants (43,940 exact over Z[i] and mod 65537) ----

def run_seven_unshared():
    """Verify all 43,940 four-by-four Hermitian Gram determinants are nonzero
    both over Z[i] and modulo 65537 (with i = 256)."""
    row = [(0, 0), (2, 0), (2, 2), (1, 1)]
    off = {(0, 0)}
    for a, b in row[1:]:
        for _ in range(4):
            off.add((a, b))
            a, b = -b, a
    assert len(off) == 13
    off_list = sorted(off)

    def conj(z):
        return (z[0], -z[1])

    def csub(u, v):
        return (u[0] - v[0], u[1] - v[1])

    def cadd(u, v):
        return (u[0] + v[0], u[1] + v[1])

    count = 0
    min_det = None
    for u0, u1, u2 in combinations_with_replacement(row, 3):
        u = (u0, u1, u2)
        uc = (conj(u0), conj(u1), conj(u2))
        s00 = (64 - (u0[0] * u0[0] + u0[1] * u0[1]), 0)
        s11 = (64 - (u1[0] * u1[0] + u1[1] * u1[1]), 0)
        s22 = (64 - (u2[0] * u2[0] + u2[1] * u2[1]), 0)
        p01 = _mul_c(uc[0], u[1])
        p02 = _mul_c(uc[0], u[2])
        p12 = _mul_c(uc[1], u[2])
        for e, f, g in product(off_list, repeat=3):
            # Schur complement S = 8*M22 - u^* u^T satisfies det(S) = 64 * det(M).
            s01 = (8 * e[0] - p01[0], 8 * e[1] - p01[1])
            s10 = conj(s01)
            s02 = (8 * f[0] - p02[0], 8 * f[1] - p02[1])
            s20 = conj(s02)
            s12 = (8 * g[0] - p12[0], 8 * g[1] - p12[1])
            s21 = conj(s12)
            m0 = csub(_mul_c(s11, s22), _mul_c(s12, s21))
            m1 = csub(_mul_c(s10, s22), _mul_c(s12, s20))
            m2 = csub(_mul_c(s10, s21), _mul_c(s11, s20))
            det_s = cadd(csub(_mul_c(s00, m0), _mul_c(s01, m1)), _mul_c(s02, m2))
            assert det_s[1] == 0 and det_s[0] % 64 == 0
            det_m = det_s[0] // 64
            assert det_m != 0 and det_m % 65537 != 0
            if min_det is None or det_m < min_det:
                min_det = det_m
            count += 1
    assert count == 43940 and min_det == -64


# ---- Ten-qubit commuting-pair representatives (patterns.py) ----

def run_patterns():
    def twist(x):
        return x ^ ((x & 1) << 1)

    def local(a, b):
        return min(4 * a + b, 4 * twist(a) + twist(b))

    letters = sorted({local(a, b) for a in range(4) for b in range(4)})
    z = tuple(tuple(local((i // 4) ^ a, (i % 4) ^ b) for i in range(16)) for a, b in product((0, 2), repeat=2))

    def ops(i):
        a, b = divmod(i, 4)
        return [local(u, v) for u, v in ((a, b), (b, a), (a ^ b, b), (a, a ^ b), (b, a ^ b), (a ^ b, a))]

    m = [ops(i) for i in range(16)]
    transforms = [tuple(Z[m[i][j]] for i in range(16)) for Z in z for j in range(6)]
    cases = []
    n = 10
    for w in combinations_with_replacement(letters, n):
        if sum(v & 1 for v in w) % 2 or sum(v >> 2 & 1 for v in w) % 2:
            continue
        if sum(v % 4 != v // 4 and v % 4 > 0 and v // 4 > 0 for v in w) % 2:
            continue
        if any(tuple(sorted(t[i] for i in w)) < w for t in transforms):
            continue
        if all(v // 4 == 0 for v in w):
            continue
        for odd in range(1 + int(all(v & 5 for v in w))):
            a, b = [sum((((v // d) & 1) + ((v // d >> 1 & 1) << n)) << j for j, v in enumerate(w)) for d in (4, 1)]
            if odd:
                a ^= (a & 1) << n
                b ^= (b & 1) << n
            for i, j in product((1, -1), repeat=2):
                cases.append((a * i, b * j))
    assert len(cases) == 2800
    with open("pairs.txt", "w") as out:
        for a, b in cases:
            print(a, b, file=out)


# ---- Projection list, coverage, real-target & local-equivalence verification ----

D_PARITY = 1023 << 10


def _read(name):
    return [tuple(map(int, line.split())) for line in Path(name).read_text().splitlines() if line.strip()]


def _write_pairs(name, pairs):
    with open(name, "w") as output:
        for a, b in pairs:
            print(a, b, file=output)


def _commutes(x, y):
    return _orth(x, y, 10)


def _times(a, b, n=10):
    assert _orth(a, b, n) and abs(a) != abs(b)

    def h(x):
        return (x & (x >> n)).bit_count()

    x, y = abs(a), abs(b)
    k = h(x) + h(y) - h(x ^ y) + 2 * (x >> n & y).bit_count()
    assert k % 2 == 0
    return (-1 if (a * b < 0) ^ bool(k % 4) else 1) * (x ^ y)


def _transform(p, order, twist):
    x = sum(((abs(p) >> i) & 1025) << j for j, i in enumerate(order))
    sign = 1 if p > 0 else -1
    if (twist & (x >> 10) & ~x).bit_count() % 2:
        sign = -sign
    return sign * (x ^ ((twist & x) << 10))


def _code(p, q):
    x = _times(p, q)
    return min((q, x, _times(D_PARITY, q), _times(D_PARITY, x)), key=abs)


def _ordered_pair(a, b):
    for first, other in ((a, b), (b, a), (_times(a, b), a)):
        for t in (first, _times(first, D_PARITY)):
            x = abs(t)
            equator = [j for j in range(10) if x >> j & 1]
            z = [j for j in range(10) if x >> j & 1025 == 1024]
            free = [j for j in range(10) if x >> j & 1025 == 0]
            k, l = len(equator), len(z)
            if k > 6 or l > len(free):
                continue
            f = equator + z + free
            twist = (abs(_transform(t, f, 0)) >> 10) & ((1 << k) - 1)
            if t < 0 and l:
                twist |= 1 << k
            if twist.bit_count() % 2:
                twist |= 1 << (k + l)
            p = _transform(t, f, twist)
            if p in (3072, -3):
                continue
            yield p, _code(p, _transform(other, f, twist))


def _fixed_ops(p):
    k = (abs(p) & 1023).bit_count()
    l = (abs(p) >> 10).bit_count()
    for j, block in enumerate((range(k), range(k, k + l), range(k + l, 10))):
        for a, b in zip(block, block[1:]):
            order = list(range(10))
            order[a], order[b] = b, a
            yield order, 0
            if j:
                yield list(range(10)), (1 << a) + (1 << b)


def _compose(f, t, h, u):
    return tuple(f[i] for i in h), sum((t >> i & 1) << j for j, i in enumerate(h)) ^ u


def run_prepare():
    pairs = _read("pairs.txt")
    census_rows = _read("census.expected")
    assert len(pairs) == len(census_rows) == 2800
    census = {(a, b): (v0, m, z) for a, b, v0, m, z in census_rows}
    assert set(census) == set(pairs)

    counts_m = Counter()
    all6, n7 = [], []
    for a, b in pairs:
        v0, m, z = census[a, b]
        assert m in (1, 2, 4, 16384) and (m == 16384) == (v0 == 0)
        if m != 1:
            assert z == 0
        # Every pair representative admits a commuting annihilating Bell projector.
        space = {r ^ t ^ u for r in (0, D_PARITY) for t in (0, abs(a)) for u in (0, abs(b))}
        assert _dark_pair(space, both=False) is not None
        counts_m[m] += 1
        if m == 2:
            all6.append((a, b))
        elif m == 1 and z:
            n7.append((a, b))

    assert counts_m == {16384: 1, 4: 16, 2: 123, 1: 2660}
    assert len(all6) == 123 and len(n7) == 297
    _write_pairs("all6.txt", all6)
    _write_pairs("n7.txt", n7)


def _signed_orbit(p, q):
    types = []
    free = {0}
    signature = 2 * int(p < 0) + 4 * int(q < 0)
    for j in range(10):
        a = (abs(p) >> j & 1) + 2 * (abs(p) >> (j + 10) & 1)
        b = (abs(q) >> j & 1) + 2 * (abs(q) >> (j + 10) & 1)
        x = 4 * a + b
        y = x ^ ((x & 5) << 1)
        t = 1 + 2 * (a == 2) + 4 * (b == 2)
        types.append(min(x, y))
        if y < x:
            signature ^= t
        if x == y:
            free |= {k ^ t for k in free}
    arrangements = factorial(10) // prod(factorial(x) for x in Counter(types).values())
    active = sum(bool(x & 5) for x in types)
    key = tuple(sorted(types)), min(x ^ signature for x in free)
    return key, arrangements * (1 << active) * len(free) // 2


def _first_allowed(p):
    for t in (p, _times(p, D_PARITY)):
        x, z = abs(t) % 1024, abs(t) >> 10
        if x.bit_count() > 6:
            return False
        if not x and z.bit_count() == 2:
            return False
        if x.bit_count() == 2 and not z & ~x and t < 0:
            return False
    return True


def _verify_signed_coverage(pairs, small_rank, permits):
    all_orbits, eligible = {}, {}
    for a, b in pairs:
        rank = small_rank.get((a, b), 5)
        for z, w in permutations((a, b, _times(a, b)), 2):
            for p, q in product((z, _times(D_PARITY, z)), (w, _times(D_PARITY, w))):
                assert _commutes(p, q) and _commutes(p, D_PARITY) and _commutes(q, D_PARITY)
                assert _independent((abs(p), abs(q), D_PARITY))
                key, size = _signed_orbit(p, q)
                assert all_orbits.setdefault(key, (rank, size)) == (rank, size)
                if rank <= 4 and _first_allowed(p):
                    eligible[key] = rank, size
    assert len(all_orbits) == 27756 and len(eligible) == 428
    total = Counter()
    for rank, size in all_orbits.values():
        total[rank] += size
    assert sum(total.values()) == 4 * ((1 << 19) - 2) * ((1 << 18) - 4) == 549745328160
    assert total == {0: 2160, 3: 2583360, 4: 93450240, 5: 549649292400}

    found, physical = {}, Counter()
    for p, table in permits.items():
        k, l = (abs(p) % 1024).bit_count(), (abs(p) >> 10).bit_count()
        assert k <= 6 and 2 * l <= 10 - k and _first_allowed(p)
        choices = comb(10, k) * (1 << k) * comb(10 - k, l)
        choices *= (1 if 2 * l == 10 - k else 2) * (1 if l == 0 else 2)
        original = set()
        for q, n in table.items():
            rank = 3 if n == 5 else 4
            u = _times(p, q)
            for b in (q, _times(q, D_PARITY), u, _times(u, D_PARITY)):
                assert b not in original
                original.add(b)
                physical[rank] += choices
                for a in (p, _times(p, D_PARITY)):
                    key, size = _signed_orbit(a, b)
                    assert found.setdefault(key, (rank, size)) == (rank, size)
        assert len(original) == 4 * len(table)
    assert eligible == found
    direct = Counter()
    for rank, size in eligible.values():
        direct[rank] += size
    assert direct == physical == {3: 1028160, 4: 46468800}


def _parse_realgram_odd_parts():
    lines = [line.strip() for line in Path("realgram.expected").read_text().splitlines() if line.strip()]
    idx = 0
    expected_totals = (9529569, 3472875, 2480625)
    expected_surv = (1, 1, 0)
    odd_parts = set()
    for b in range(3):
        parts = lines[idx].split()
        idx += 1
        assert parts == ["class", str(b), "total", str(expected_totals[b]), "survivors", str(expected_surv[b])]
        for _ in range(expected_surv[b]):
            row = tuple(map(int, lines[idx].split()))
            idx += 1
            odd_parts.add(row[1])
    assert idx == len(lines)
    assert odd_parts == {5, 11}
    return odd_parts


def _verify_real_targets_24(reps, realgram_odd_parts):
    """Direct checks on all 24 six-qubit ordered targets needed for lifting:
    L T = T, signed check group of order 16, odd part of ||T||^2 in {1, 3, 7, 9}
    (disjoint from realgram survivors {5, 11}), and both Bell projectors commuting
    with the check group."""
    c10 = _cat_v(10)
    count = 0
    for p, q, n, *_ in reps:
        if n != 6:
            continue
        count += 1
        h = _project_v(_project_v(c10, p, 10), q, 10)
        # T = (1 - i) (I + p)(I + q) |cat_10>
        t = {j: _mul_c(z, (1, -1)) for j, z in h.items()}
        # L T = T, where L = X^{\otimes 10} K
        assert {j ^ 1023: (r, -s) for j, (r, s) in t.items()} == t
        g = _unsigned_checks(t, 10)
        assert len(g) == 16
        # Confirm every element of g fixes T up to sign (+/- 1).
        for u in g:
            img = _pauli_v(t, u, 10)
            assert img == t or img == _timesv(t, -1)
        # Both annihilating Bell projectors commute with g and are independent mod g.
        assert _dark_pair(g, both=True) is not None
        d = _odd_part(_norm_v(t))
        assert d in (1, 3, 7, 9)
        assert _odd_square_free(d) not in realgram_odd_parts
    assert count == 24


def _verify_local_rank3_equivalence(permits):
    """Verify both directions of the local rank-three characterization (Computation 11):
    for p in {15, -15, 15360, 12291}, permitted rank-3 outcomes are exactly the local
    outcomes whose four-site projection is a single nonzero stabilizer ray (and for the
    other five p, no rank-3 outcome occurs)."""
    local_ps = {15, -15, 15360, 12291}
    assert set(permits) == {-63, -15, 15, 63, 12291, 15360, 49167, 61443, 196671}
    for p, table in permits.items():
        if p not in local_ps:
            assert all(n != 5 for n in table.values())
            continue
        # Forward + mask test on all permitted outcomes at p.
        for q, n in table.items():
            x, z = abs(q) & 1008, (abs(q) >> 10) & 1008
            is_local = x in (0, 512) and z in (0, 1008)
            assert is_local == (n == 5)
            if is_local:
                assert x == 0
        # Converse: enumerate every local Pauli commuting with p and D on the 4-site support
        # and confirm that every local rank-3 outcome is permitted with n == 5.
        p4 = (1 if p > 0 else -1) * ((abs(p) & 15) + ((abs(p) >> 10) << 4))
        labels4 = [t for t in range(1, 256) if _orth(t, p4, 4) and t < (t ^ abs(p4))]
        assert len(labels4) == 63
        targets4 = [
            _project_v(
                {j: UNITS_T[j.bit_count() // 2] for j in range(16) if j.bit_count() % 2 == parity},
                p4,
                4,
            )
            for parity in (0, 1)
        ]
        local_rank3 = set()
        odd_flip_rank3 = 0
        for t in labels4:
            x4, z4 = t & 15, t >> 4
            # Flip bit 9 when x4 has odd weight so the lifted label commutes with D.
            x10 = x4 | (512 if x4.bit_count() % 2 else 0)
            for s in (1, -1):
                q4 = s * t
                imgs = [_project_v(v, q4, 4) for v in targets4]
                nz = [v for v in imgs if v]
                if len(nz) == 1 and _is_stabilizer(nz[0]):
                    if x4.bit_count() % 2:
                        odd_flip_rank3 += 1
                    q10 = s * (x10 + (z4 << 10))
                    local_rank3.add(_code(p, q10))
        assert odd_flip_rank3 == 0
        p5 = {q for q, n in table.items() if n == 5}
        assert local_rank3 == p5


def run_split():
    pairs = _read("pairs.txt")
    census = {(a, b): (v0, m, z) for a, b, v0, m, z in _read("census.expected")}
    all6_in = _read("all6.txt")
    n7_in = _read("n7.txt")
    all6_rows = _read("all6a.expected")
    four7_rows = _read("four7a.expected")

    # Assert exact 1-to-1 row counts with inputs (no silently skipped pairs).
    assert len(all6_rows) == len(all6_in) == 123
    assert len(four7_rows) == len(n7_in) == 297
    assert {(r[0], r[1]) for r in all6_rows} == set(all6_in)
    assert {(r[0], r[1]) for r in four7_rows} == set(n7_in)

    data = {}
    small_rank = {}
    for (a, b), (v0, m, _) in census.items():
        if m == 16384:
            assert v0 == 0
            small_rank[a, b] = 0
        elif m == 4:
            data[a, b] = 5
            small_rank[a, b] = 3

    rank3_6 = 0
    rank4_6 = 0
    rej_6 = 0
    for a, b, n, passed, yes, kept, sol, tri, *stats in all6_rows:
        assert n == 6 and passed >= yes >= kept >= 0 and all(x >= 0 for x in stats)
        if sol or tri:
            data[a, b] = 6
            if yes >= 3 * ((1 << n) - 1):
                assert tri == 1
                assert list(_ordered_pair(a, b)) == []
                small_rank[a, b] = 3
                rank3_6 += 1
            else:
                assert tri == 0 and sol > 0
                small_rank[a, b] = 4
                rank4_6 += 1
        else:
            assert yes < 3 * ((1 << n) - 1)
            rej_6 += 1
    assert (rank3_6, rank4_6, rej_6) == (3, 32, 88)

    rank4_7 = 0
    rej_7 = 0
    for a, b, n, passed, yes, kept, sol, tri, *stats in four7_rows:
        assert n == 7 and passed >= yes >= kept >= 0 and all(x >= 0 for x in stats)
        assert yes < 3 * ((1 << n) - 1) and tri == 0
        if sol:
            data[a, b] = 7
            small_rank[a, b] = 4
            rank4_7 += 1
        else:
            rej_7 += 1
    assert (rank4_7, rej_7) == (25, 272)
    assert Counter(small_rank.values()) == {0: 1, 3: 19, 4: 57}

    n6b = [t for t in all6_in if t not in data]
    assert len(n6b) == 88
    _write_pairs("n6b.txt", n6b)

    starts = defaultdict(dict)
    for (a, b), n in data.items():
        for p, q in _ordered_pair(a, b):
            assert q not in starts[p] or starts[p][q][0] == n
            starts[p][q] = (n, a, b)
    with open("orients.txt", "w") as reps_out, open("permits.txt", "w") as full_out:
        for p, table in sorted(starts.items()):
            visited = set()
            for q, (n, a, b) in table.items():
                if q in visited:
                    continue
                seen, todo = {q}, [q]
                for x in todo:
                    for f, t in _fixed_ops(p):
                        u = _code(p, _transform(x, f, t))
                        if u not in seen:
                            seen.add(u)
                            todo.append(u)
                assert not seen & visited
                visited |= seen
                assert all(table[t][0] == n for t in seen & table.keys())
                print(p, q, n, len(seen), a, b, file=reps_out)
                for r in sorted(seen):
                    print(p, r, n, a, b, file=full_out)

    reps = _read("orients.txt")
    assert len(reps) == 66
    assert Counter(r[2] for r in reps) == {5: 14, 6: 24, 7: 28}
    _write_pairs("jobs.txt", sorted((p, q) for p, q, n, *_ in reps if n >= 6))

    pdata = defaultdict(dict)
    for p, q, n, _, _ in _read("permits.txt"):
        pdata[p][q] = n
    assert sum(len(m) for m in pdata.values()) == 1780

    # Verify real-Gram exclusion on all 24 six-qubit targets, signed coverage counts,
    # and both directions of the local rank-three equivalence.
    realgram_odd_parts = _parse_realgram_odd_parts()
    _verify_real_targets_24(reps, realgram_odd_parts)
    _verify_signed_coverage(pairs, small_rank, pdata)
    _verify_local_rank3_equivalence(pdata)

    with open("panels.txt", "w") as out, open("actions.txt", "w") as act:
        total_planes = 0
        total_orbits = 0
        for p, m in pdata.items():
            ops = list(_fixed_ops(p))
            start = [q for h, q, *_ in reps if h == p]
            trans = {}
            for h in start:
                trans[h] = (h, tuple(range(10)), 0)
                todo = [h]
                for x in todo:
                    _, f, t = trans[x]
                    for g, u in ops:
                        w = _code(p, _transform(x, g, u))
                        if w in trans:
                            continue
                        i, v = _compose(f, t, g, u)
                        assert _code(p, _transform(h, i, v)) == w
                        trans[w] = (h, i, v)
                        todo.append(w)
            assert trans.keys() == m.keys()
            for w, (h, f, t) in trans.items():
                print(p, w, h, t, *f, file=act)
            moves = [{x: _code(p, _transform(x, f, t)) for x in m} for f, t in ops]
            seen, hist = set(), Counter()
            for q in start:
                for r in m:
                    if abs(q) == abs(r) or not _commutes(q, r):
                        continue
                    s = _code(p, -_times(q, r))
                    if s not in m:
                        continue
                    triple = tuple(sorted((q, r, s)))
                    if triple in seen:
                        continue
                    seen.add(triple)
                    todo = [triple]
                    for v in todo:
                        for move in moves:
                            y = tuple(sorted(move[i] for i in v))
                            if y not in seen:
                                seen.add(y)
                                todo.append(y)
                    sig = "".join(map(str, sorted(m[i] for i in triple)))
                    hist[sig] += 1
                    total_planes += len(todo)
                    total_orbits += 1
                    print(p, *triple, sig, len(todo), *(trans[j][0] for j in triple), file=out)
    assert total_orbits == 146 and total_planes == 92491


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    cmd = sys.argv[1]
    if cmd == "six_site":
        run_six_site_triples()
    elif cmd == "seven_unshared":
        run_seven_unshared()
    elif cmd == "patterns":
        run_patterns()
    elif cmd == "prepare":
        run_prepare()
    elif cmd == "split":
        run_split()
    else:
        raise ValueError(f"unknown command {cmd!r}")
