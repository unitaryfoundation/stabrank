"""Finite binary support, signed Pauli and local group enumerations."""

from collections import Counter, defaultdict


from itertools import combinations_with_replacement


def basis(rows):
    result = []
    for value in rows:
        for pivot in result:
            value = min(value, value ^ pivot)
        if value:
            result = [min(y, y ^ value) for y in result] + [value]
            result.sort(reverse=True)
    return tuple(result)


def span(rows):
    out = [0]
    for x in rows:
        out += [x ^ y for y in out]
    return out


def directions(first=5):
    """Output dimension, size of first permutation block, basis and coset shifts."""
    even = [x for x in range(512) if x.bit_count() % 2 == 0]
    for k in range(first, 9):
        checks = 8 - k
        seen = set()
        for columns in combinations_with_replacement(range(1 << checks), 9):
            if columns in seen:
                continue
            rows = [
                sum(((x >> j) & 1) << i for i, x in enumerate(columns)) for j in range(checks)
            ]
            if any(row.bit_count() % 2 for row in rows) or len(basis(rows)) != checks:
                continue
            seen.add(columns)
            queue = [columns]
            while queue:
                current = queue.pop()
                for i in range(checks):
                    for j in range(checks):
                        if i == j:
                            continue
                        moved = tuple(sorted(x ^ (((x >> i) & 1) << j) for x in current))
                        if moved not in seen:
                            seen.add(moved)
                            queue.append(moved)
            split = -1
            if k == 8:
                support = tuple((1 << j) ^ 256 for j in range(8))
                split = 0
            elif k == 7:
                s = min(rows[0].bit_count(), 9 - rows[0].bit_count())
                support = tuple(
                    [(1 << j) ^ (1 << (s - 1)) for j in range(s - 1)]
                    + [(1 << j) ^ 256 for j in range(s, 8)]
                )
                split = s - 1
            else:
                support = basis(
                    x for x in even if all((x & v).bit_count() % 2 == 0 for v in rows)
                )
            assert len(support) == k and len(basis(support)) == k
            live = set(span(support))
            shifts = [0]
            for x in even:
                if x not in live:
                    shifts += [v ^ x for v in shifts]
                    live.update([y ^ x for y in live])
            assert len(shifts) == 1 << (8 - k) and len(live) == 256
            yield (k, split, *support, *shifts)


S = 512
D = 511 * 512


def obs(t):
    x = abs(t) % S
    z = abs(t) // S
    l = (z & ~x).bit_count()
    s = 1 if t >= 0 else -1
    if not l:
        return s * (16 >> (x.bit_count() // 2))
    if l + x.bit_count() == 9:
        return (
            s
            * (16 >> (x.bit_count() // 2))
            * (-1 if ((z & x).bit_count() - x.bit_count() // 2) % 2 else 1)
        )
    return 0


def prod(a, b):
    x, y = abs(a) % S, abs(b) % S
    z, w = abs(a) // S, abs(b) // S
    g = (
        2 * ((a < 0) + (b < 0) + ((z & y).bit_count() % 2))
        + (x & z).bit_count()
        + (y & w).bit_count()
        - ((x ^ y) & (z ^ w)).bit_count()
    )
    assert g % 2 == 0
    return (abs(a) ^ abs(b)) * (1 if g % 4 == 0 else -1)


def allowed(p):
    x = abs(p) % S
    z = abs(p) // S
    return not (x == 0 and z.bit_count() in [2, 7] or (x.bit_count() == 2 and obs(p) == -8))


def key(p):
    x = abs(p) % S
    z = abs(p) // S
    l = (z & ~x).bit_count()
    return x.bit_count() * 100 + min(l, 9 - x.bit_count() - l) * 10 + int(obs(p) < 0)


def letter(x, j):
    x = abs(x)
    return (x >> j & 1) | ((x >> (j + 9) & 1) << 1)


def primary(code):
    flip = code // 100
    z = (code % 100) // 10
    return (-1 if code & 1 else 1) * ((1 << flip) - 1 + (((1 << z) - 1) << (9 + flip)))


def comm(a, b):
    return not (((abs(a) // 512 & abs(b)) ^ (abs(a) & (abs(b) // 512))).bit_count() % 2)


def generators(p):
    # The p stabilizer subgroup: equal-letter permutations and allowed flip sets
    x = abs(p) % 512
    z = abs(p) // 512
    pairs = []
    for start in range(8):
        if letter(p, start) == letter(p, start + 1):
            pairs.append(start)
    rows = {}
    for t in range(1, 512):
        if t & x or ((z & t).bit_count() + t.bit_count() * z.bit_count()) % 2:
            continue
        if t & (t - 1) and t.bit_count() != 2:
            continue
        a = t
        while a and (a & -a) in rows:
            a ^= rows[a & -a]
        if a:
            rows[a & -a] = a

    def generate(q):
        yield prod(p, q)
        yield prod(D, q)
        u = abs(q)
        s = 1 if q > 0 else -1
        for shift in pairs:
            a = ((u ^ (u >> 1)) >> shift) & 513
            if a:
                yield (u ^ (3 * a << shift)) * s
        for t in rows.values():
            v = (u ^ ((t & u) << 9)) * s
            b = (u >> 9) & ~u
            if ((b & t).bit_count() + t.bit_count() * b.bit_count()) & 1:
                v = -v
            if v != q:
                yield v

    return generate


def scanroot(p):
    gen = generators(p)
    seen = set()
    for x in range(512):
        if x.bit_count() & 1:
            continue
        for z in range(512):
            t = x + 512 * z
            if t in (0, abs(p), D, abs(p) ^ D) or not comm(t, p):
                continue
            for q in (t, -t):
                if q in seen:
                    continue
                orbit = [q]
                seen.add(q)
                for a in orbit:
                    for b in gen(a):
                        if b not in seen:
                            seen.add(b)
                            orbit.append(b)
                yield q, orbit
    assert len(seen) == 8 * (2**14 - 1), len(seen)


identity = tuple(range(9))


def gperm(x, f):
    return sum(((x >> b) & 1) << i for i, b in enumerate(f))


def act(q, f, t):
    u = abs(q)
    x = gperm(u % 512, f)
    z = gperm(u // 512, f)
    v = x + 512 * (z ^ (t & x))
    b = z & ~x
    if (q < 0) ^ bool(((b & t).bit_count() + t.bit_count() * b.bit_count()) & 1):
        v = -v
    return v


def compose(f, t, g, u):
    return tuple(f[k] for k in g), gperm(t, g) ^ u


def gen(p):
    for i in range(8):
        if letter(p, i) != letter(p, i + 1):
            continue
        f = list(identity)
        f[i], f[i + 1] = f[i + 1], f[i]
        yield tuple(f), 0
    rows = {}
    for t in range(1, 512):
        if act(p, identity, t) != p:
            continue
        a = t
        while a and (a & -a) in rows:
            a ^= rows[a & -a]
        if a:
            rows[a & -a] = a
            yield identity, a


def code(p, q):
    if abs(q) > abs(q) ^ D:
        q = prod(q, D)
    r = prod(q, p)
    if abs(r) > abs(r) ^ D:
        r = prod(r, D)
    return q if abs(q) < abs(r) else r


def prepare(p, base):
    ops = list(gen(p))
    indices = {}
    trans = {}
    ids = {}
    origins = []
    for q, i, num in base:
        h = code(p, q)
        origins.append(h)
        assert h not in trans
        trans[h] = (q, identity, 0)
        todo = [h]
        for x in todo:
            indices[x] = i
            _, f, t = trans[x]
            for o in ops:
                w = code(p, act(x, *o))
                if w in trans:
                    continue
                a, b = compose(f, t, *o)
                assert code(p, act(q, a, b)) == w
                trans[w] = (q, a, b)
                todo.append(w)
        assert len(todo) * 4 == num
    moves = [{x: code(p, act(x, *o)) for x in trans} for o in ops]
    return ops, indices, trans, origins, moves


def groups():
    out = defaultdict(list)
    for r in open(".permit"):
        p, q, i, n = map(int, r.split())
        out[p].append((q, i, n))
    return out


three = {2, 9, 460}


def rank(i):
    return 3 if i in three else 4


# The active block has m physical sites, one of them fixed by p after decoding.
def local_labels(p, m):
    out = {}
    for x in range(1 << m):
        for z in range(1 << m):
            u = x + 512 * z
            if u in (0, abs(p)) or not comm(p, u):
                continue
            u += 256 * (x.bit_count() % 2)
            for s in (-1, 1):
                out[code(p, s * u)] = s * u
    assert len(out) == 2 * (4 ** (m - 1) - 1)
    return out


def local_groups(p, labels):
    layer = {frozenset()}
    yield from layer
    for _ in range(3):
        child = set()
        for g in layer:
            top = max(map(abs, g), default=0)
            for h in labels:
                if abs(h) <= top or not all(comm(h, t) for t in g):
                    continue
                u = {h} | {code(p, prod(t, h)) for t in g}
                if all(abs(t) >= abs(h) for t in u):
                    child.add(g | u)
        layer = child
        yield from layer


def project(v, t):
    """Apply I + t on the active block, using pairs of integers."""
    x = abs(t) % 512
    z = abs(t) // 512
    assert x < len(v) and z < len(v)
    out = []
    for i, (r, b) in enumerate(v):
        a, c = v[i ^ x]
        k = ((x & z).bit_count() + 2 * ((z & (i ^ x)).bit_count() + (t < 0))) % 4
        u, w = ((a, c), (-c, a), (-a, -c), (c, -a))[k]
        out.append((r + u, b + w))
    return out


def sectors(p, m, q, labels):
    """Compute each branch in the two parity components of the active block."""
    units = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    f = [
        [
            units[((i.bit_count() + 1) // 2) % 4] if i.bit_count() % 2 == e else (0, 0)
            for i in range(1 << m)
        ]
        for e in range(2)
    ]

    def parts(words):
        v = f
        for t in (p, *words):
            v = [project(w, t) for w in v]
        return v

    def profile(words):
        return [sum(r * r + b * b for r, b in w) for w in parts(words)]

    raw = labels[q]
    assert (abs(raw) % 512).bit_count() % 2 == 0
    v = parts([raw])
    assert sum(bool(n) for n in profile([raw])) == 1
    # m-1 independent active checks, all with even flip, certify the local ray.
    fixed = set()
    for t, u in labels.items():
        if abs(u) & 256 or not comm(raw, u):
            continue
        if all(project(w, u) == [(2 * a, 2 * b) for a, b in w] for w in v):
            fixed.add(t)
    assert q in fixed and len(fixed) == (1 << (m - 1)) - 1
    if m == 4:
        return fixed
    r = next(iter(sorted(fixed - {q})))
    raw_r = labels[r]
    assert profile([raw, -raw_r]) == [0, 0]
    opposite = code(p, -prod(q, r))
    records = []
    for a, b, t in [(raw, raw_r, q), (-raw, raw_r, opposite), (-raw, -raw_r, -r)]:
        w = profile([a, b])
        assert sum(bool(u) for u in w) == 1
        records.append((max(w), w.index(max(w)), t))
    records.sort()
    (n, e, t), (n2, e2, t2), (h, g, u) = records
    assert h == 2 * n == 2 * n2 and n > 0
    if p == 3584:
        assert e == e2 == g
        for y in (t, t2):
            assert {key(y), key(prod(p, y))} <= {200, 201, 210}
    if p == 2051:
        assert e != e2
    if p == 512:
        assert e == e2 != g
    return fixed


def check_active(p, table, origins, stream):
    """Pass all three-qubit group options to the incidence check."""
    if not any(i in (2, 9) for i in table.values()):
        return
    m = 4 if p in (6147, 7680, 15, -15) else 3
    labels = local_labels(p, m)
    if p == 512:
        # Only the two representatives on sites 1 and 2 of the last eight.
        for q in origins:
            if table[q] == 2:
                sectors(p, m, q, labels)
        return
    assert p in (3584, 2051, 6147, 7680, 15, -15)
    assert all((q in labels) == (i in (2, 9)) for q, i in table.items())
    fixed = {q: sectors(p, m, q, labels) for q, i in table.items() if i in (2, 9)}
    if m == 3:
        return
    L = sorted(labels)
    GS = sorted(local_groups(p, L), key=lambda g: (len(g), sorted(g)))
    assert Counter(map(len, GS)) == {0: 1, 1: 126, 3: 1260, 7: 1080}
    H = [q for q in origins if q in fixed]
    print(p, 3, len(L), len(GS), len(H), file=stream)
    print(*(L.index(-q) for q in H), file=stream)
    for g in GS:
        valid = []
        for q, checks in fixed.items():
            if -q in g or len(g & checks) >= (7 if q in g else 3):
                valid.append(-q)
        print(
            len(g),
            *(L.index(u) for u in sorted(g)),
            len(valid),
            *(L.index(v) for v in valid),
            file=stream,
        )


# These are choices of starting representatives, not rank data.
# Each target and every claimed equivalence are reconstructed and checked.
SEEDS = (
    (21, 131072, -240),
    (38, 229376, -48),
    (50, 131072, 122880),
    (54, 229376, 155648),
    (57, -480, 253952),
    (64, -384, -120),
    (144, -480, 258048),
    (148, 245760, 208896),
    (153, 504, 258048),
    (154, 504, -258048),
    (155, -504, -258048),
    (162, 131072, 252),
    (163, 131072, -252),
    (299, 504, 260096),
    (300, -504, 260096),
    (311, 258048, 2552),
    (312, -258048, 2552),
    (330, -480, -30),
    (461, 510, -261120),
    (462, -510, 261120),
    (2, 131072, -192),
    (9, -384, -96),
    (460, 510, 261120),
)


def prepare_inputs():
    with open("directions", "w") as out:
        for row in directions(4):
            print(*row, file=out)
    with open("positive", "w") as out:
        for row in SEEDS:
            print(*row, file=out)
    types = set()
    for w in range(0, 9, 2):
        for l in range(1 + (9 - w) // 2):
            for neg in range(1 if l else 2):
                k = 100 * w + 10 * l + neg
                p = primary(k)
                if p and allowed(p):
                    types.add(k)
    assert len(types) == 16
    count = 0
    with open("ordered", "w") as f:
        for k in sorted(types):
            p = primary(k)
            assert k == key(p)
            for q, orbit in scanroot(p):
                print(p, q, len(orbit), file=f)
                count += 1
    assert count == 1615


def classify():
    planes = 0
    with open(".actions", "w") as f1, open(".panels", "w") as f2, open(".groups", "w") as f3:
        by_first = groups()
        assert {key(p) for p in by_first} == {
            10,
            30,
            40,
            210,
            220,
            230,
            400,
            401,
            410,
            420,
            600,
            601,
            610,
            800,
            801,
        }
        for p, base in by_first.items():
            ops, indices, trans, origins, moves = prepare(p, base)
            check_active(p, indices, origins, f3)
            for t, (q, f, a) in trans.items():
                print(p, t, indices[t], q, a, *f, file=f1)
            assert all(i != 460 or p in (255, 512) for i in indices.values())
            if p == 512:
                assert all(10 not in (key(q), key(prod(p, q))) for q in indices)
                assert [i for q, i in indices.items() if i == 2].count(2) == 168
                continue
            if p == 255:
                assert [q for q, i in indices.items() if i == 460] == [code(p, 130560)]
            seen = set()
            for q in origins:
                for r in trans:
                    if abs(q) == abs(r) or not comm(q, r):
                        continue
                    s = code(p, -prod(q, r))
                    if s not in trans:
                        continue
                    triple = tuple(sorted((q, r, s)))
                    if triple in seen:
                        continue
                    seen.add(triple)
                    todo = [triple]
                    for x in todo:
                        for step in moves:
                            y = tuple(sorted(step[h] for h in x))
                            if y not in seen:
                                seen.add(y)
                                todo.append(y)
                    order = sorted(triple, key=lambda x: (-rank(indices[x]), indices[x], x))
                    pat = [indices[x] for x in order]
                    assert sum(i in three for i in pat) in (0, 1, 3)
                    print(p, *order, *pat, len(todo), file=f2)
                    planes += 1
    assert planes == 143
