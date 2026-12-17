"""Python stages for the exact chi(cat_10) >= 9 proof:
six-qubit optimal triples, ten-qubit commuting-pair representatives,
and ordered projection / plane-orbit generation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations, product
import json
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


# ---- Six-qubit magic cat optimal triples (triple.py + optimal.py) ----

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
        for v in W:
            used_rays.add(tuple(v))
    assert stats == {(-2, -2, -2, -2, 0, 0, 8, 16, 16): 16}
    for k in (1, 3):
        assert not used_rays & {tuple(x * ROOTS[k * (j.bit_count() % 2)] for j, x in enumerate(v)) for v in used_rays}
    assert len(used_rays) == 48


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


# ---- Projection list & plane-orbit generation (generate.py) ----

D_PARITY = 1023 << 10


def _read(name):
    return [tuple(map(int, line.split())) for line in Path(name).read_text().splitlines()]


def _write_pairs(name, pairs):
    with open(name, "w") as output:
        for a, b in pairs:
            print(a, b, file=output)


def run_prepare():
    keep = _read("keep.txt")
    new = {(a, b): (n, m, z) for a, b, n, m, z in _read("census.expected")}
    assert len(new) == 2800 and len(keep) == len(set(keep)) == 274
    assert all(new[t][1] != 1 or new[t][2] for t in keep)
    assert all(t in keep or (n and m == 1) for t, (n, m, z) in new.items())
    _write_pairs("all6.txt", [t for t in keep if new[t][1] == 2])
    _write_pairs("n7.txt", [t for t in keep if new[t][1] == 1])
    _write_pairs("more.txt", [t for t, (_, m, z) in new.items() if t not in keep and z])


def _good_pairs():
    data = {}
    for filename in ("all6a.expected", "four7a.expected"):
        for a, b, n, passed, actual, kept, solution, triple, *_ in _read(filename):
            if solution or triple:
                data[a, b] = n
    counts = {(a, b): m for a, b, _, m, _ in _read("census.expected")}
    for a, b in _read("keep.txt"):
        if counts[a, b] == 4:
            data[a, b] = 5
    return data


def _commutes(x, y):
    a, b = abs(x), abs(y)
    return ((a >> 10 & b) ^ (b >> 10 & a)).bit_count() % 2 == 0


def _times(a, b):
    assert _commutes(a, b) and abs(a) != abs(b)

    def h(x):
        return (x & (x >> 10)).bit_count()

    x, y = abs(a), abs(b)
    k = h(x) + h(y) - h(x ^ y) + 2 * (x >> 10 & y).bit_count()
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


def run_split():
    data = _good_pairs()
    _write_pairs("n6b.txt", [t for t in _read("all6.txt") if t not in data])

    starts = defaultdict(dict)
    for (a, b), n in data.items():
        for p, q in _ordered_pair(a, b):
            assert q not in starts[p] or starts[p][q][0] == n
            starts[p][q] = (n, a, b)
    with open("orients.txt", "w") as reps, open("permits.txt", "w") as full:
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
                print(p, q, n, len(seen), a, b, file=reps)
                for r in sorted(seen):
                    print(p, r, n, a, b, file=full)
    reps = _read("orients.txt")
    _write_pairs("jobs.txt", sorted((p, q) for p, q, n, *_ in reps if n >= 6))

    pdata = defaultdict(dict)
    for p, q, n, _, _ in _read("permits.txt"):
        pdata[p][q] = n
    with open("panels.txt", "w") as out, open("actions.txt", "w") as act:
        for p, m in pdata.items():
            ops = list(_fixed_ops(p))
            start = [q for h, q, *_ in _read("orients.txt") if h == p]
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
                    print(p, *triple, sig, len(todo), *(trans[j][0] for j in triple), file=out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    cmd = sys.argv[1]
    if cmd == "six_site":
        run_six_site_triples()
    elif cmd == "patterns":
        run_patterns()
    elif cmd == "prepare":
        run_prepare()
    elif cmd == "split":
        run_split()
    else:
        raise ValueError(f"unknown command {cmd!r}")
