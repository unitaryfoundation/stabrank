"""Stage 1 exact local classifications and cut-bound checks for chi(CCZ^3) >= 8."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import isqrt
from pathlib import Path

# --- Exact three-qubit stabilizer rays (from base/local/local.py & orbit.py) ---
F_CCZ = (2, 0, 0, 0, 0, 0, 0, 0)
ZERO = -1
UNITS = ((1, 0), (0, 1), (-1, 0), (0, -1), (0, 0))


def _flats_3q():
    for i in range(8):
        yield (i,)
    for i, j in combinations(range(8), 2):
        yield i, i ^ j
    for i, j, k in combinations(range(8), 3):
        if k < (i ^ j ^ k):
            yield i, i ^ j, i ^ k
    yield 0, 1, 2, 4


@lru_cache(maxsize=1)
def rays_3q():
    """Return all 1,080 three-qubit stabilizer rays (indices 0..7 are basis kets)."""
    out = []
    for t, *basis in _flats_3q():
        n = len(basis)
        for linear in product(range(4), repeat=n):
            for quadratic in product((0, 2), repeat=n * (n - 1) // 2):
                vec = [ZERO] * 8
                for x in product(range(2), repeat=n):
                    i = t
                    for a, b in zip(x, basis):
                        i ^= a * b
                    val = sum(a * b for a, b in zip(linear, x))
                    val += sum(a * u * v for a, (u, v) in zip(quadratic, combinations(x, 2)))
                    vec[i] = val % 4
                out.append(tuple(vec))
    assert len(set(out)) == len(out) == 1080
    return tuple(out)


def aligned(s):
    """Return True if every non-diagonal Pauli check of s has the sign compatible with F_CCZ."""
    for h, z in product(range(1, 8), range(8)):
        if any((s[i] == ZERO) != (s[i ^ h] == ZERO) for i in range(8)):
            continue
        phases = {
            (s[i] + 2 * (i & z).bit_count() - s[i ^ h]) % 4
            for i in range(8)
            if s[i] != ZERO
        }
        if len(phases) == 1 and phases != {0 if z == 0 else 2}:
            return False
    return True


def overlaps(a, b):
    """Return True if <a|b> != 0 over Z[i]."""
    re = im = 0
    for x, y in zip(a, b):
        if x != ZERO and y != ZERO:
            u, v = UNITS[(x - y) % 4]
            re += u
            im += v
    return bool(re or im)


def _search_cover(masks, stop, threshold):
    totals = [0] * (stop + 1)

    def visit(start, depth, counts):
        totals[depth] += 1
        if depth == stop:
            yield counts[-1]
            return
        for i in range(start, len(masks)):
            m = masks[i]
            if counts[-1] & m:
                continue
            nxt = [counts[0] | m]
            nxt.extend(counts[j] | (m & counts[j - 1]) for j in range(1, threshold))
            yield from visit(i, depth + 1, nxt)

    hits = list(visit(0, 0, [0] * threshold))
    return hits, totals


def check_local_rays_and_spans():
    """Verify the 1,080 3-qubit rays, 30 aligned rays, lem:UV 5-element cover, and 15 two-ray spans."""
    rs = rays_3q()
    bras = [x for x in rs if overlaps(F_CCZ, x)]
    good = [s for s in rs if aligned(s)]
    dim = Counter(sum(i != ZERO for i in s) for s in good)
    assert len(bras) == 926 and len(good) == 30 and dim == {1: 8, 4: 14, 8: 8}

    masks = [sum(1 << j for j, t in enumerate(bras) if not overlaps(s, t)) for s in good]
    lines = [
        sum(1 << j for j, t in enumerate(bras) if t[a] == t[b] == ZERO)
        for a, b in combinations(range(8), 2)
    ]
    # lem:UV: five-element multiset enumeration over the 58 types (30 aligned rays + 28 lines)
    hits5, counts5 = _search_cover(masks + lines, 5, 2)
    assert not hits5 and counts5 == [1, 58, 1711, 3992, 2556, 0], counts5
    hits6, _ = _search_cover(masks + lines, 6, 2)
    assert not hits6
    hits7, _ = _search_cover(masks + lines, 7, 3)
    assert not hits7
    survives = [sum(1 << j for j, s in enumerate(rs) if overlaps(t, s)) for t in bras]
    hits_six, _ = _search_cover(masks, 6, 3)
    count_six = 0
    for triple in hits_six:
        count_six += 1
        remaining = (1 << len(rs)) - 1
        while triple and remaining:
            bit = triple & -triple
            remaining &= survives[bit.bit_length() - 1]
            triple ^= bit
        assert not remaining
    assert count_six > 0

    p = 1000033
    assert all(p % j for j in range(2, isqrt(p) + 1)) and p > 4**4
    assert (350504**2 + 1) % p == 0
    groups = defaultdict(list)
    for s in rs:
        z = [(a + b * 350504) % p for a, b in map(UNITS.__getitem__, s)]
        v = [(x + z[0]) % p for x in z[1:]]
        r = pow(next(u for u in v if u), -1, p)
        groups[tuple((x * r) % p for x in v)].append(s)
    shapes = Counter()
    for g in groups.values():
        for a, b in combinations(g, 2):
            da, db = (8 - v.count(ZERO) for v in (a, b))
            assert (da, db) in [(1, 8), (4, 4)]
            shapes[da, db] += 1
            if da == 4:
                assert all((x == ZERO) != (y == ZERO) for x, y in zip(a, b))
                for s in (a, b):
                    assert len({(x - y) % 4 for x, y in zip(s, F_CCZ) if x != ZERO}) == 1
            else:
                j = a.index(0)
                q = [(x - y) % 4 for x, y in zip(b, F_CCZ)]
                assert all(u == (q[j] + 2) % 4 for k, u in enumerate(q) if k != j)
    assert shapes == {(1, 8): 8, (4, 4): 7}
    return len(rs), len(good), dict(shapes)


def check_local_projections_and_aux(local_blocks_output: str):
    """Verify 56 CS + 28 binary-clause local outcomes, 44 CCC/CCO/COO coverage, and phase maps."""
    c = o = 0
    for h, z in product(range(1, 8), range(8)):
        pivot = h & -h
        odd = (h & z).bit_count() & 1
        for neg in (range(2) if odd else [int(z != 0)]):
            row = []
            for x in range(8):
                if x & pivot:
                    continue
                y = x ^ h
                phase = odd + 2 * (neg + (z & y).bit_count() + (y == 0))
                a, b = UNITS[phase % 4]
                sign = 1 - 2 * (x == 0)
                row.append((1 + sign * a, sign * b))
            if odd:
                common = next(v for v in row if row.count(v) == 3)
                other = next(v for v in row if v != common)
                u, v = common
                assert common != (0, 0) and other in [(-v, u), (v, -u)]
                c += 1
            else:
                assert sorted(a * a + b * b for a, b in row) == [0, 4, 4, 4]
                o += 1
    assert (c, o) == (56, 28)

    def pauli2(p, j):
        x, z = p & 3, (p >> 2) & 3
        return j ^ x, (2 * (p >> 4) + ((x & z).bit_count() & 1) + 2 * (j & z).bit_count()) % 4

    def reps2(letter):
        choices = [1, 4] if letter == "C" else [1, 4, 5]
        out = {}
        for perm in permutations(range(4)):
            if letter == "O" and perm[0]:
                continue
            for t in ([0, 2] if letter == "O" else [1]):
                a = [
                    (int(perm[j] == 0) - int(j == 0)) if letter == "C" else t * int(j == 0)
                    for j in range(4)
                ]
                for p in range(16):
                    result = []
                    for j in range(4):
                        i, b = pauli2(p, j)
                        result.append((perm[i], (b + a[i] - a[j]) % 4))
                    qs = [q for q in range(32) if all(pauli2(q, perm[j]) == result[j] for j in range(4))]
                    assert len(qs) == 1
                    q = qs[0] & 15
                    if q in choices:
                        out[p] = choices.index(q)
        assert set(out) == set(range(1, 16))
        return out

    code = {ch: reps2(ch) for ch in "CO"}
    logs = [ln for ln in local_blocks_output.splitlines() if ln.strip()]
    done = {(s.split()[0], int(s.split()[1])) for s in logs if s.endswith(" excluded")}
    assert len(done) == len(logs) == 44
    for s in ("CCC", "CCO", "COO"):
        needed = set()
        for label in product(range(1, 16), repeat=3):
            if not any(v & 3 for v in label):
                continue
            parts = [code[ch][v] for ch, v in zip(s, label)]
            r = s.count("C")
            ordered = sorted(parts[:r]) + sorted(parts[r:])
            q = sum((1, 64, 65)[u] << (2 * j) for j, u in enumerate(ordered))
            needed.update([(s, q), (s, q + 4096)])
        assert needed == {row for row in done if row[0] == s}

    for x, y, t in product(range(2), repeat=3):
        w = (t, x ^ t, y ^ t, x ^ y ^ t)
        assert sum(w) % 2 == 0
        phase = sum(w) - 2 * (w[1] + w[2])
        assert (phase + 2 * x * y - 4 * t * x * y) % 8 == 0
        v = (x ^ y) * (x ^ t)
        assert x + y + t == (x ^ y ^ t) + 2 * (x ^ v)


# --- Exact Pauli generator recovery & 4-term lift classification (from base/cut/verify.py & classify.py) ---
def _indep_bits(rows):
    pivots = {}
    for h in rows:
        u = h
        while u:
            p = u.bit_length() - 1
            if p not in pivots:
                pivots[p] = u
                yield h
                break
            u ^= pivots[p]


def parity(x: int) -> int:
    return x.bit_count() & 1


def generators_from_ray(ray):
    N = len(ray)
    n = N.bit_length() - 1
    support = [x for x in range(N) if ray[x] != -1]
    t = support[0]
    basis = list(_indep_bits(x ^ t for x in support))
    assert len(support) == 1 << len(basis)
    checks = list(_indep_bits(z for z in range(N) if not any(parity(z & h) for h in basis)))
    labels = [(0, z, 2 * parity(z & t)) for z in checks]
    for h in basis:
        d = ray[t ^ h] - ray[t]
        equations = [(v, (ray[t ^ v ^ h] - ray[t ^ v] - d) % 4) for v in basis]
        z = next((z for z in range(N) if all(2 * parity(z & v) == r for v, r in equations)), None)
        assert z is not None
        labels.append((h, z, (d - 2 * parity(z & t)) % 4))
    assert len(list(_indep_bits(h + N * z for h, z, _ in labels))) == len(labels) == n
    for h, z, p in labels:
        assert p % 2 == parity(h & z)
        assert all(parity(h & w) == parity(z & u) for u, w, _ in labels)
        for x in range(N):
            y = ray[x]
            assert ray[x ^ h] == (-1 if y == -1 else (y + p + 2 * parity(z & x)) % 4)
    return [[x, z, (p - parity(x & z)) // 2] for x, z, p in labels]


def classify_four_term_lifts(raw_path: Path):
    """Verify the 1,152 lifts and 32,928 entangled four-term decompositions of CCZ^2."""
    shapes = Counter()
    solutions = set()
    target = [(-1) ** ((j < 8) + ((j & 7) == 0)) for j in range(64)]
    stats = {}
    summary_lines = []
    for row in raw_path.read_text().splitlines():
        if not row.startswith("identity "):
            if row.strip():
                summary_lines.append(row.strip())
            continue
        _, sign, d, *values = row.split()
        vals = list(map(int, values))
        assert len(vals) == 256
        terms = [tuple(vals[i : i + 64]) for i in range(0, 256, 64)]
        assert [sum(a) for a in zip(*terms)] == [int(d) * x for x in target]
        key = tuple(sorted(tuple(Fraction(x, int(d)) for x in term) for term in terms))
        assert key not in solutions
        solutions.add(key)
        shape = []
        for v in terms:
            if v not in stats:
                moduli = {abs(x) for x in v if x}
                assert len(moduli) == 1
                gen = generators_from_ray([-1 if x == 0 else 2 * int(x < 0) for x in v])
                group = [0]
                for x, z, s in gen:
                    group.extend([a ^ (x + 64 * z) for a in group])
                yy = sum(parity(a & (a >> 6) & 7) for a in group)
                points = 64 - v.count(0)
                stats[v] = (yy, points, moduli.pop())
            y, pt, c = stats[v]
            shape.append((y, pt, Fraction(c, abs(int(d)))))
        for v, (y, points, c) in zip(terms, shape):
            assert sum(a * b for a, b in zip(v, target)) * int(d) > 0
            if y:
                assert (y, points, c) in ((16, 4, 2), (16, 8, 2), (16, 32, 1))
            else:
                assert (points, c) in ((1, 4), (32, 1))
        shapes[tuple(sorted(shape))] += 1

    assert len(summary_lines) == 9
    # Assert groups, spanning-triple hits, and lifts for all nine two-copy projection jobs:
    # the seven non-(Y,Y) jobs have 32 rays and 0 hits (carrying chi(CS f)>=4, chi(O f)>=4,
    # the (Y,X) bound >=4 for lem:XXX, and alignment of product factors); both (Y,Y) jobs
    # have 128 rays, 16 hits, and 576 lifts.
    expected_jobs = {
        (9, 0, 0): (32, 0, 0),
        (9, 0, 1): (32, 0, 0),
        (9, 1, 0): (32, 0, 0),
        (9, 1, 1): (32, 0, 0),
        (9, 8, 0): (32, 0, 0),
        (9, 8, 1): (32, 0, 0),
        (9, 9, 0): (128, 16, 576),
        (9, 9, 1): (128, 16, 576),
        (1, 0, 1): (32, 0, 0),
    }
    seen_cases = {}
    for ln in summary_lines:
        parts = ln.split()
        assert parts[3] == "pass" and parts[5] == "groups" and parts[7] == "hit" and parts[9] == "lifts"
        key = (int(parts[0]), int(parts[1]), int(parts[2]))
        seen_cases[key] = (int(parts[6]), int(parts[8]), int(parts[10]))
    assert seen_cases == expected_jobs, seen_cases

    assert len(solutions) == 1152
    assert len(shapes) == 4
    totals = Counter()
    for shape, count in shapes.items():
        incidence = sum(yy for yy, _, _ in shape)
        totals[tuple(sorted(yy for yy, _, _ in shape))] += Fraction(count * 28 * 28, incidence)
    assert totals == {(0, 0, 0, 16): 9408, (0, 0, 16, 16): 23520}
    assert sum(totals.values()) == 32928
    return len(solutions), int(sum(totals.values()))


# --- Five-term cut exclusion (from base/cut/cuts.py, finish.py, lines.py, both.py) ---
P_CUT = 998244353
ROOT_CUT = pow(3, (P_CUT - 1) // 4, P_CUT)
assert P_CUT > 8**8 and (ROOT_CUT * ROOT_CUT + 1) % P_CUT == 0
assert all(P_CUT % j for j in range(2, isqrt(P_CUT) + 1))
UNITS_CUT = (1, ROOT_CUT, P_CUT - 1, P_CUT - ROOT_CUT, 0)

P_JOINT = 2**64 - 2**32 + 1
_P_JOINT_PRIME_FACTORS = (2, 3, 5, 17, 257, 65537)
assert (P_JOINT - 1) == (2**32) * 3 * 5 * 17 * 257 * 65537
assert all(all(q % j for j in range(2, isqrt(q) + 1)) for q in _P_JOINT_PRIME_FACTORS)
# Deterministic Lucas primality proof for P_JOINT with primitive root 7:
assert pow(7, P_JOINT - 1, P_JOINT) == 1
assert all(pow(7, (P_JOINT - 1) // q, P_JOINT) != 1 for q in _P_JOINT_PRIME_FACTORS)
assert P_JOINT > 14**14 and pow(7, (P_JOINT - 1) // 2, P_JOINT) == P_JOINT - 1
ROOT_JOINT = pow(7, (P_JOINT - 1) // 4, P_JOINT)
assert (ROOT_JOINT * ROOT_JOINT + 1) % P_JOINT == 0
UNITS_JOINT = (1, ROOT_JOINT, P_JOINT - 1, P_JOINT - ROOT_JOINT, 0)


def _bits(a: int):
    while a:
        m = a & -a
        yield m.bit_length() - 1
        a ^= m


def _paulis_3q(s):
    g = set()
    for h, z in product(range(8), repeat=2):
        if any((s[i] == -1) != (s[i ^ h] == -1) for i in range(8)):
            continue
        q = {(s[i ^ h] - s[i] - 2 * (z & i).bit_count()) % 4 for i in range(8) if s[i] != -1}
        if len(q) == 1:
            g.add((h, z, q.pop()))
    assert len(g) == 8
    return g


def _codes_3q(rs):
    out = defaultdict(list)
    for i, s in enumerate(rs):
        g = _paulis_3q(s)
        goods = [(h, z, q) for h, z, q in g if (not h and z) or (h and q == 2 * int(z != 0))]
        out[()].append(i)
        for x in goods:
            out[(x,)].append(i)
        for x, y in combinations(sorted(goods), 2):
            h, z, r = x
            k, w, q = y
            t = (h ^ k, z ^ w, (r + q + 2 * (z & k).bit_count()) % 4)
            if t > y and t in goods:
                out[(x, y, t)].append(i)
    assert all(len(v) == {0: 1080, 1: 60, 3: 6}[len(k)] for k, v in out.items())
    return out


def _symmetries_3q(rs):
    index = {s: i for i, s in enumerate(rs)}

    def transform(phi):
        out = []
        for r in rs:
            raw = [-1 if r[x] == -1 else (r[x] + 2 * ((x == 0) + (j == 0))) % 4 for j, x in enumerate(phi)]
            t = next(x for x in raw if x != -1)
            out.append(index[tuple((x - t) % 4 if x != -1 else -1 for x in raw)])
        return out

    gens = []
    for x in (1, 2, 4):
        gens.append(transform([j ^ x for j in range(8)]))
        for y in (1, 2, 4):
            if x != y:
                gens.append(transform([j ^ (y if j & x else 0) for j in range(8)]))
    return gens


def _mark_orbit(c, seen, gens):
    work = [c]
    seen.add(c)
    while work:
        x = work.pop()
        for g in gens:
            k = tuple(sorted(g[j] for j in x))
            if k not in seen:
                seen.add(k)
                work.append(k)


def _setup_cut(rs):
    v = [[UNITS_CUT[x] for x in r] for r in rs]
    ts = [t for t in rs if overlaps(t, F_CCZ)]
    zero = [0] * len(rs)
    classes = []
    for j, t in enumerate(ts):
        dual = [0 if x == -1 else UNITS_CUT[-x % 4] for x in t]
        scale = pow((sum(dual) - 2 * dual[0]) % P_CUT, -1, P_CUT)
        row = [x * scale % P_CUT for x in dual]
        ids = []
        for i, w in enumerate(v):
            u = sum(a * b for a, b in zip(w, row)) % P_CUT
            if not u:
                zero[i] |= 1 << j
            ids.append(u)
        classes.append(ids)
    assert (len(ts), len(rs)) == (926, 1080)
    return ts, zero, classes


def _independent_mod(rows, p):
    piv = {}
    for w in rows:
        v = w
        for j, r in piv.items():
            if v[j]:
                v = [(x - v[j] * y) % p for x, y in zip(v, r)]
        if any(v):
            k = next(i for i, x in enumerate(v) if x)
            a = pow(v[k], -1, p)
            piv[k] = [x * a % p for x in v]
            yield w


def _rank_mod(rows, p):
    return len(list(_independent_mod(rows, p)))


def _constraints_cut(g, ts):
    projected = []
    classes = defaultdict(lambda: defaultdict(int))
    zero = 0
    for j, t in enumerate(ts):
        f = sum(UNITS_CUT[x] for x in t) - 2 * UNITS_CUT[t[0]]
        fc = sum(UNITS_CUT[-x % 4] for x in t if x != -1) - 2 * (UNITS_CUT[-t[0] % 4] if t[0] != -1 else 0)
        v = [0] * 8
        vc = [0] * 8
        for x, z, r in (*g, (0, 0, 0)):
            for i, u in enumerate(t):
                if u != -1:
                    phase = (u + r + 2 * (i & z).bit_count()) % 4
                    v[i ^ x] += UNITS_CUT[phase]
                    vc[i ^ x] += UNITS_CUT[-phase % 4]
        v = [x % P_CUT for x in v]
        projected.append(([x * fc % P_CUT for x in v], [x * f % P_CUT for x in vc]))
        if not any(v):
            zero |= 1 << j
            continue
        w = next(x for x in v if x)
        a = pow(w, -1, P_CUT)
        classes[tuple(x * a % P_CUT for x in v)][f * a % P_CUT] |= 1 << j
    conflicts = []
    for values in classes.values():
        if len(values) > 1:
            allbits = sum(values.values())
            for m in values.values():
                conflicts.append((m, allbits ^ m))
    return zero, conflicts, projected


def _real_span_cut(triple, images):
    basis = []
    for k in _bits(triple):
        v, w = images[k]
        if any(sum(a * b - c * d for a, b, c, d in zip(v, y, w, x)) % P_CUT for x, y in basis):
            return False
        if len(basis) < 8 and _rank_mod([v] + [x for x, _ in basis], P_CUT) > len(basis):
            basis.append((v, w))
    return True


def run_cut_exclusions():
    """Exclude all five-factor local cuts (product-only and entangled-line)."""
    rs = list(rays_3q())
    good = [i for i, s in enumerate(rs) if aligned(s)]
    ts, ms, vals = _setup_cut(rs)
    gens = _symmetries_3q(rs)
    for g in gens:
        assert sorted(g[i] for i in good) == good

    # Part A: Five product terms (cuts.py + finish.py)
    nr = len(ms)
    allrays = (1 << nr) - 1
    allowed_mask = sum(1 << j for j in good)
    killed = [sum(1 << i for i, m in enumerate(ms) if (m >> j) & 1) for j in range(len(vals))]

    @lru_cache(None)
    def equal_rows(j, h):
        return sum(1 << k for k, (s, t) in enumerate(zip(vals[j], vals[h])) if s == t and s)

    def eligible(tmask):
        if not tmask:
            return allrays
        j = (tmask & -tmask).bit_length() - 1
        tmask ^= 1 << j
        pool = allrays
        for h in _bits(tmask):
            pool &= equal_rows(j, h)
            if not pool:
                break
        return pool & ~killed[j]

    def feasible(c, trip):
        for x in c:
            t = trip & ~ms[x]
            it = _bits(t)
            first = next(it, None)
            if first is not None and any(vals[j][x] != vals[first][x] for j in it):
                return False
        return True

    starts, fours, fives = set(), set(), set()
    five = []
    for a, b in combinations_with_replacement(good, 2):
        for y in good:
            c = tuple(sorted((a, b, y)))
            if c in starts:
                continue
            _mark_orbit(c, starts, gens)
            triple = ms[a] & ms[b] & ms[y]
            for d in _bits(eligible(triple) & allowed_mask):
                q = tuple(sorted(c + (d,)))
                if q in fours:
                    continue
                trip = triple | (ms[d] & ((ms[a] & ms[b]) | (ms[b] & ms[y]) | (ms[y] & ms[a])))
                if not feasible(q, trip):
                    continue
                _mark_orbit(q, fours, gens)
                pairs = 0
                for i, j in combinations(q, 2):
                    pairs |= ms[i] & ms[j]
                for e in _bits(eligible(trip)):
                    r = tuple(sorted(q + (e,)))
                    if r in fives:
                        continue
                    t = trip | (pairs & ms[e])
                    if not feasible(r, t):
                        continue
                    _mark_orbit(r, fives, gens)
                    five.append((r, t))

    assert len(five) == 424
    assert Counter(sum(i in good for i in c) for c, _ in five) == {4: 392, 5: 32}
    assert sum(not t for _, t in five) == 0

    rv = [[UNITS_CUT[x] for x in r] for r in rs]
    f_vec = [P_CUT - 1] + [1] * 7
    gs = _codes_3q(rs)
    matrices = [list(_independent_mod((rv[i] for i in sub), P_CUT)) for sub in gs.values()]
    assert all(len(M) * (len(g) + 1) == 8 for M, g in zip(matrices, gs))
    matrices.extend([[rv[i]] for i in good])
    tests = [_constraints_cut(g, ts) for g in gs] + [
        _constraints_cut(tuple(_paulis_3q(rs[i]) - {(0, 0, 0)}), ts) for i in good
    ]

    @lru_cache(None)
    def valid_pool(t):
        return [
            i
            for i, (z, cs, images) in enumerate(tests)
            if not (t & z) and not any((t & m) and (t & n) for m, n in cs) and _real_span_cut(t, images)
        ]

    @lru_cache(None)
    def passes_pair(i, j, a, b):
        W = matrices[i] + matrices[j] + [rv[a], rv[b]]
        return _rank_mod(W, P_CUT) == _rank_mod(W + [f_vec], P_CUT)

    prod_out = []
    for c, t in five:
        assert t
        pool = valid_pool(t)
        if not pool:
            continue
        for i, j in combinations_with_replacement(pool, 2):
            if all(passes_pair(i, j, x, y) for x, y in combinations(c, 2)):
                A = [rv[x] for x in c]
                B, D = matrices[i], matrices[j]
                r = _rank_mod([f_vec] + A + B + D, P_CUT)
                if (
                    r > _rank_mod(A + B + D, P_CUT)
                    or r > _rank_mod([f_vec] + A + B, P_CUT)
                    or r > _rank_mod([f_vec] + A + D, P_CUT)
                ):
                    continue
                prod_out.append((c, i, j))
    assert not prod_out

    # Part B: Entangled-line local cuts (lines.py) + joint 64-entry test (both.py)
    m_list = [ms[i] for i in good]
    line_pairs = list(combinations(range(8), 2))
    m_list.extend(sum(1 << j for j, t in enumerate(ts) if t[a] == t[b] == -1) for a, b in line_pairs)
    ok_lines = [
        sum(
            1 << j
            for j, t in enumerate(ts)
            if (t[a] == t[b] == -1) or (t[a] != -1 and t[b] != -1 and (t[a] - t[b]) % 2)
        )
        for a, b in line_pairs
    ]
    line_counts = Counter()
    possible = []

    def rec(c, s, q, r):
        if len(c) == 5:
            assert r
            if sum(m_list[i] & r == r for i in c) < 2:
                return
            if any(i >= 30 and r & ok_lines[i - 30] != r for i in c):
                return
            assert all(i < 30 or r & m_list[i] == r for i in c)
            if c[-1] < 30:
                return
            for i in c:
                if i < 30 and len({vals[k][good[i]] for k in _bits(r & ~m_list[i])}) > 1:
                    return
            line_counts[sum(i >= 30 for i in c)] += 1
            possible.append((tuple(c), r))
            return
        for i in range(c[-1] if c else 0, len(m_list)):
            x = m_list[i]
            if not (x & r):
                rec(c + [i], s | x, q | (s & x), r | (q & x))

    rec([], 0, 0, 0)
    assert line_counts == {1: 812, 2: 3360, 3: 2044}

    line_gens = []
    for g in gens:
        new = [good.index(g[j]) for j in good]
        new.extend(30 + line_pairs.index(tuple(sorted((g[a], g[b])))) for a, b in line_pairs)
        line_gens.append(new)

    seen_l = set()
    remaining = []
    stats_l = Counter()
    for c, t in possible:
        if c in seen_l:
            continue
        _mark_orbit(tuple(c), seen_l, line_gens)
        nl = sum(i >= 30 for i in c)
        stats_l[nl, "orbits"] += 1
        pool = valid_pool(t)
        if not pool:
            continue
        stats_l[nl, "pool"] += 1
        linecols = [[rv[x] for x in line_pairs[i - 30]] for i in c if i >= 30]
        prod_cols = [[rv[good[i]]] for i in c if i < 30]
        for i, j in combinations_with_replacement(pool, 2):
            if len(prod_cols) + (i >= len(gs)) + (j >= len(gs)) >= 5:
                continue
            U, V = matrices[i], matrices[j]
            A = sum(linecols + prod_cols, [])
            r = _rank_mod([f_vec] + A + U + V, P_CUT)
            if (
                r > _rank_mod(A + U + V, P_CUT)
                or r > _rank_mod([f_vec] + A + U, P_CUT)
                or r > _rank_mod([f_vec] + A + V, P_CUT)
            ):
                continue
            allterms = linecols + prod_cols + [U, V]
            if any(_rank_mod([f_vec] + sum(allterms[:k] + allterms[k + 1 :], []), P_CUT) < r for k in range(5)):
                continue
            if any(
                _rank_mod(U + V + sum(killed_pair, []) + [f_vec], P_CUT)
                > _rank_mod(U + V + sum(killed_pair, []), P_CUT)
                for killed_pair in combinations(linecols + prod_cols, 2)
            ):
                continue
            stats_l[nl, "survive"] += 1
            assert len(U) <= 2 and len(V) <= 2
            remaining.append((c, i, j))
    assert (stats_l[1, "survive"], stats_l[2, "survive"], stats_l[3, "survive"]) == (1, 5, 3)
    assert len(remaining) == 9

    # Joint 64-entry test modulo P_JOINT = 2^64 - 2^32 + 1
    rv_j = [[UNITS_JOINT[x] for x in r] for r in rs]
    f_j = [P_JOINT - 1] + [1] * 7
    mats_j = [list(_independent_mod((rv_j[i] for i in sub), P_JOINT)) for sub in gs.values()] + [
        [rv_j[i]] for i in good
    ]

    def tensor(v, w):
        return [x * y % P_JOINT for x in v for y in w]

    F_j = tensor(f_j, f_j)

    def line_vec(x, y, s):
        c0, d0 = line_pairs[x - 30]
        h0, k0 = line_pairs[y - 30]
        vec = [0] * 64
        a0, b0 = 1 - 2 * (s & 1), 1 - 2 * (s >> 1)
        vec[8 * c0 + h0] = 1
        vec[8 * d0 + h0] = ROOT_JOINT * a0 % P_JOINT
        vec[8 * c0 + k0] = ROOT_JOINT * b0 % P_JOINT
        vec[8 * d0 + k0] = a0 * b0 % P_JOINT
        return vec

    def viable(E):
        assert len(E) <= 14
        r = _rank_mod(E, P_JOINT)
        if _rank_mod(E[1:], P_JOINT) != r:
            return False
        for j in range(1, 6):
            if _rank_mod(E[1:j] + E[j + 1 :], P_JOINT) != r:
                return False
        return True

    joint_count = Counter()
    for (b, i, j), (c, u, v) in combinations_with_replacement(remaining, 2):
        n = sum(q < 30 for q in b)
        if n != sum(q < 30 for q in c):
            continue
        for e, h in ((u, v), (v, u)):
            U = [tensor(x, y) for x in mats_j[i] for y in mats_j[e]]
            V = [tensor(x, y) for x in mats_j[j] for y in mats_j[h]]
            for a in permutations(c[:n]):
                P = [tensor(rv_j[good[x]], rv_j[good[y]]) for x, y in zip(b, a)]
                for d in permutations(c[n:]):
                    for signs in product(range(4), repeat=5 - n):
                        E = [F_j] + P + [line_vec(x, y, s) for x, y, s in zip(b[n:], d, signs)] + U + V
                        joint_count[n, "tested"] += 1
                        assert not viable(E)

    assert joint_count == {(2, "tested"): 9216, (3, "tested"): 5760, (4, "tested"): 192}
    return 424, sum(joint_count.values())
