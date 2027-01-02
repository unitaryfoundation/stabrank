"""Block affine symmetries of four controlled-S states, including Pauli signs."""

import itertools as it

from itertools import product, combinations

import math

D = 256


def prod(a, b, d=D):
    r, s = abs(a), abs(b)

    def f(t):
        return ((t % d) & (t // d)).bit_count()

    h = f(r) + f(s) - f(r ^ s) + 2 * ((r // d & s).bit_count() + (a < 0) + (b < 0))
    assert h % 2 == 0
    return (r ^ s) * (-1 if h % 4 else 1)


def comm(a, b):
    return not (((abs(a) // 256 & abs(b)) ^ (abs(a) & (abs(b) // 256))).bit_count() & 1)


def phase(y):
    return int(y == 3)


def local(A, anti):
    # |x> maps to i^(f(Ax)-eps f(x)) |Ax>, conjugating for eps=-1.
    result = []
    eps = (-1) ** anti
    for t in range(16):
        a, b = t % 4, t // 4
        x = A[0] ^ A[a]
        ph = []
        for i in range(4):
            assert A[i] ^ A[i ^ a] == x
            ph.append(
                (
                    eps
                    * ((a & b).bit_count() + 2 * (i & b).bit_count() + phase(i) - phase(i ^ a))
                    + phase(A[i ^ a])
                    - phase(A[i])
                )
                % 4
            )
        match = []
        for z in range(4):
            for s in (0, 1):
                if all(
                    ((x & z).bit_count() + 2 * (A[i] & z).bit_count() + 2 * s) % 4 == ph[i]
                    for i in range(4)
                ):
                    match.append((-1) ** s * (x + 4 * z))
        assert len(match) == 1
        result.append(match[0])
    assert len(set(map(abs, result))) == 16
    return result


identity = (0, 1, 2, 3)
perms = list(it.permutations(identity))
maps = [local(A, 0) for A in perms]
reversal = local(identity, 1)


def value(a):
    x, z = abs(a) % 4, abs(a) // 4
    phases = [
        ((x & z).bit_count() + 2 * (i & z).bit_count() + phase(i) - phase(i ^ x)) % 4
        for i in range(4)
    ]
    assert phases.count(1) == phases.count(3)
    return (phases.count(0) - phases.count(2)) // 2 * (-1 if a < 0 else 1)


F = [value(a) for a in range(16)]


def block(t, k):
    return ((abs(t) >> (2 * k)) & 3) + 4 * ((abs(t) >> (2 * k + 8)) & 3)


def unpack(t):
    return [block(t, k) for k in range(4)]


def join(lst, sign=1):
    return (
        sign
        * math.prod(-1 if t < 0 else 1 for t in lst)
        * sum(((abs(t) % 4) + (abs(t) // 4) * 256) << (2 * k) for k, t in enumerate(lst))
    )


def key(t):
    h = unpack(t)
    w = sum(x % 4 != 0 for x in h)
    l = sum(x % 4 == 0 and x != 0 for x in h)
    s = (t < 0) ^ bool(sum(F[x] < 0 for x in h) % 2)
    return 100 * w + 10 * l + int(not l and s)


def canonical(k):
    w = k // 100
    l = (k // 10) % 10
    return join([1] * w + [4] * l + [0] * (4 - w - l), (-1) ** (k % 2))


def first():
    for w in range(5):
        for l in range(5 - w):
            for sign in range(1 if l else 2):
                k = 100 * w + 10 * l + sign
                if k not in [0, 1, 10, 101]:
                    yield canonical(k)


def code(p, t):
    return t if abs(t) < (abs(t) ^ abs(p)) else prod(p, t)


def sym(p):
    h = unpack(p)

    # Represent a generator by multiplication of signed local images.
    def gen(k, m):
        out = [maps[0]] * 4
        out[k] = m
        return out

    def move(A, f=identity):
        def step(t):
            return join([M[block(t, i)] for i, M in zip(f, A)], -1 if t < 0 else 1)

        assert step(p) == p
        return step

    extra = []
    inv = []
    for k, i in enumerate(h):
        if k and i == h[k - 1]:
            f = list(identity)
            f[k], f[k - 1] = f[k - 1], f[k]
            yield move([maps[0]] * 4, f)
        subgroup = [a for a in maps[1:] if a[i] == i]
        generated = {tuple(maps[0])}
        base = []
        for a in subgroup:
            if tuple(a) in generated:
                continue
            base.append(a)
            yield move(gen(k, a))
            todo = list(generated)
            for u in todo:
                for v in base:
                    b = tuple((1 if j >= 0 else -1) * v[abs(j)] for j in u)
                    if b not in generated:
                        generated.add(b)
                        todo.append(b)
        g = next((a for a in maps if i and a[i] == -i), None)
        if g is not None:
            extra.append((k, g))
        # Antiunitary corrected to fix the positive component of p.
        z = next(
            (a for a in maps if (1 if reversal[i] >= 0 else -1) * a[abs(reversal[i])] == i), None
        )
        assert z
        inv.append([(1 if j >= 0 else -1) * z[abs(j)] for j in reversal])
    for (i, u), (j, v) in zip(extra, extra[1:]):
        a = gen(i, u)
        a[j] = v
        yield move(a)
    yield move(inv)


def seconds(p):
    ops = []
    # These generators map different input blocks to disjoint output blocks.
    for g in sym(p):
        a = {x + 256 * z: g(x + 256 * z) for x in range(16) for z in range(16)}
        b = {t << 4: g(t << 4) for t in a}
        ops.append((a, b))
    seen = set()
    for t in range(1, D * D):
        if t == abs(p) or t > (t ^ abs(p)) or not comm(p, t):
            continue
        for a in (t, -t):
            if a in seen:
                continue
            todo = [a]
            seen.add(a)
            for u in todo:
                for left, right in ops:
                    x = left[abs(u) & 0x0F0F]
                    y = right[abs(u) & 0xF0F0]
                    t = abs(x) | abs(y)
                    v = code(p, -t if (x < 0) ^ (y < 0) ^ (u < 0) else t)
                    if v not in seen:
                        seen.add(v)
                        todo.append(v)
            yield a, len(todo)
    assert len(seen) == 2 * (4**7 - 1)


ZERO = (0, 0)
UNITS = ((1, 0), (0, 1), (-1, 0), (0, -1))
CS = (0, 0, 0, 1)  # exponents in base i, dropping the common 1/2


def check(ok, why):
    if not ok:
        raise ArithmeticError(why)


def parity(a):
    return a.bit_count() & 1


def act(u, state):
    """Hermitian i^|x & z| X^x Z^z. The value -1 denotes a zero entry."""
    x, z = u & 3, u >> 2
    out = [-1] * 4
    for j, phase in enumerate(state):
        if phase >= 0:
            out[j ^ x] = (phase + (x & z).bit_count() + 2 * parity(z & j)) % 4
    return tuple(out)


def inner(a, b):
    real = imag = 0
    for p, q in zip(a, b):
        if p >= 0 and q >= 0:
            r, s = UNITS[(q - p) % 4]
            real += r
            imag += s
    return real, imag


def rays():
    """Point, affine line and whole-plane rays with first entry fixed."""
    for j in range(4):
        yield tuple(0 if k == j else -1 for k in range(4))
    for j, k in combinations(range(4), 2):
        for a in range(4):
            yield tuple(0 if t == j else a if t == k else -1 for t in range(4))
    for a, b, c in product(range(4), range(4), range(2)):
        yield (0, a, b, (a + b + 2 * c) % 4)


def positive_control():
    """The known rank-three identity, scaled by eight on both sides."""
    for x in range(16):
        d = int((x & 3) == 3) + int((x >> 2) == 3)
        p, q = UNITS[x.bit_count() % 4]
        r, s = UNITS[(2 * d - x.bit_count()) % 4]
        lhs = 4 * (x == 0) - p + q - r - s, -p - q + r - s
        target = UNITS[d]
        check(lhs == (2 * target[0], 2 * target[1]), "two-copy control")
    check((0, 0, 0, 2) in set(rays()) and CS not in set(rays()), "phase control")


def local_tests():
    dictionary = tuple(rays())
    check(len(dictionary) == len(set(dictionary)) == 60, "ray list")
    dark = [b for b in dictionary if inner(b, CS) == ZERO]
    check(len(dark) == 6, "dark count")

    for u in range(1, 16):
        pu = act(u, CS)
        e, h = inner(CS, pu)
        check(h == 0 and abs(e) == (2 if u & 3 else 0), "projector")

        check(
            any(inner(act(u, b), CS) != ZERO and inner(act(u, b), pu) == ZERO for b in dark),
            "shared check",
        )

    for p in (4, -1):
        v = act(abs(p), CS)
        y = [
            tuple(l + (1 if p > 0 else -1) * r for l, r in zip(UNITS[a], UNITS[b]))
            for a, b in zip(CS, v)
        ]
        assert any(
            all(
                (v < 0 and z == ZERO)
                or (
                    v >= 0
                    and z
                    == (
                        c[0] * UNITS[v][0] - c[1] * UNITS[v][1],
                        c[0] * UNITS[v][1] + c[1] * UNITS[v][0],
                    )
                )
                for z, v in zip(y, ray)
            )
            for c in y
            if c != ZERO
            for ray in dictionary
        )
    assert {m[1] for m in maps} == {(1 if F[x] > 0 else -1) * x for x in range(16) if x % 4}
    assert {m[4] for m in maps} == {s * m for m in (4, 8, 12) for s in (1, -1)}
    assert len(set(first())) == 16
    assert all(canonical(key(p)) == p for p in first())


# These seeds are proposed normal forms. Each one is solved from its target.
examples = (
    (1, 1280, -2),
    (4, 1280, -16),
    (9, 1280, -80),
    (20, 1280, 4352),
    (22, 1280, 20480),
    (25, 1280, 20736),
    (29, 5376, -10),
    (32, 5376, -42),
    (34, 5376, -64),
    (76, 5376, 18944),
    (82, 21760, -10),
    (108, 21760, 43520),
    (490, -5, -16),
    (492, -5, -80),
)


def prepare():
    positive_control()
    local_tests()
    with open("positive", "w") as f:
        for record in examples:
            print(*record, file=f)
    with open("ordered", "w") as f:
        total = 0
        for p in first():
            for a, k in seconds(p):
                print(p, a, k, file=f)
                total += 1
        assert total == 2902


image_table = {tuple(local(A, u)): (i, u) for u in range(2) for i, A in enumerate(perms)}
assert len(image_table) == 48


def describe(g):
    r = []
    for i in range(4):
        j = next(a for a in range(4) if block(g(1 << (2 * a)), i))
        w = tuple(
            (1 if (v := g((m % 4 + 256 * (m // 4)) << (2 * j))) >= 0 else -1) * block(v, i)
            for m in range(16)
        )
        k, u = image_table[w]
        r.append((j, k, u))
    assert len({a[2] for a in r}) == 1
    return (u, [(j, k) for j, k, u in r])


def compose(f, g):
    v, B = g
    u, A = f
    return (
        u ^ v,
        [(B[j][0], perms.index(tuple(perms[k][i] for i in perms[B[j][1]]))) for j, k in A],
    )


one = 0, [(i, 0) for i in range(4)]


def classify():
    data = {}
    with open(".permit") as f:
        for line in f:
            p, q, k, size = map(int, line.split())
            assert (p, q) not in data
            data[p, q] = k, size
    assert len(data) == 68
    total = 0
    with open(".actions", "w") as act, open(".panels", "w") as panels:
        for p in first():
            ops = [(g, describe(g)) for g in sym(p)]
            allowed = {}
            for (r, q), (k, size) in data.items():
                if r != p:
                    continue
                todo = [q]
                A = {q: one}
                for v in todo:
                    for g, G in ops:
                        t = code(p, g(v))
                        if t not in A:
                            A[t] = compose(G, A[v])
                            todo.append(t)
                assert len(todo) == size
                for v, (u, w) in A.items():
                    assert v not in allowed
                    print(p, v, k, q, u, *(a for z in w for a in z), file=act)
                    allowed[v] = k
            seen = set()

            for q, r in it.combinations(allowed, 2):
                if not comm(q, r) or abs(q) == abs(r):
                    continue
                t = code(p, -prod(q, r))
                if t not in allowed:
                    continue
                w = tuple(sorted((q, r, t)))
                if w in seen:
                    continue
                seen.add(w)
                todo = [w]
                for a in todo:
                    for g, _ in ops:
                        b = tuple(sorted(code(p, g(y)) for y in a))
                        if b not in seen:
                            seen.add(b)
                            todo.append(b)
                w = sorted(w, key=lambda x: (allowed[x] == 1, allowed[x], x))
                types = tuple(allowed[x] for x in w)
                print(p, *w, *types, len(todo), file=panels)
                assert types[1] != 1 or types[0] == 1
                total += 1
    assert total == 174
