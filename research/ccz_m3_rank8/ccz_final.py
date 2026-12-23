"""Stage 5 branch obstructions, section sieve preparation, and 276-case independent cross-check."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, permutations, product
from math import prod
from pathlib import Path

from ccz_classes import dot
from ccz_orbits import f_cube, frommask, parse_frame_line


# --- Branch input preparation (from branch.py) ---
def _translates_128(r):
    seen = set()
    for x in range(128):
        y = [r[j ^ x] for j in range(128)]
        supp = tuple(k for k, v in enumerate(y) if v)
        if supp in seen:
            continue
        seen.add(supp)
        yield sorted(
            {
                tuple(v * (-1) ** (s + dot(j, z)) for j, v in enumerate(y))
                for z in range(128)
                for s in range(2)
            }
        )


def make_branch_input(classes, cid: int, orbits_path: Path, dest_path: Path):
    _, u, v, _ = classes[cid]
    source = [parse_frame_line(ln) for ln in orbits_path.read_text().splitlines()]
    with dest_path.open("w") as g:
        print(len(source), file=g)
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            print(*frommask(u ^ (a << 9), v ^ (b << 9)), file=g)
        for j, frame in enumerate(source):
            cols = sorted(frame, key=lambda x: x.count(0))
            assert len(cols) == 5
            if cid == 1:
                assert cols[0].count(0) in (0, 64)
                for c in cols:
                    if c.count(0) == 64:
                        assert all(len({((4 * k) >> d) & 1 for k, x in enumerate(c) if x}) == 2 for d in (2, 5, 8))
            print(j, file=g)
            for c in cols:
                print(*c, file=g)
    return len(source)


# --- Simultaneous exclusion for class 1 orbit 10 (from combine.py) ---
def verify_simultaneous_orbit10(classes, orbits1_path: Path, detail10_text: str):
    _, u, v, _ = classes[1]
    target = [frommask(u ^ ((b & 1) << 9), v ^ ((b >> 1) << 9)) for b in range(4)]
    original = sorted(
        parse_frame_line(orbits1_path.read_text().splitlines()[10]),
        key=lambda x: x.count(0),
    )
    assert [x.count(0) for x in original] == [64, 120, 120, 120, 127]

    def vec(s, c=1):
        return tuple(c * {"+": 1, "-": -1, ".": 0}[x] for x in s)

    def add(*vs):
        return tuple(sum(x) for x in zip(*vs))

    zero = (0,) * 128

    def times(x, a):
        return tuple(a * t for t in x)

    def apply_p(w, h, z):
        return tuple(w[j ^ h] * (-1) ** dot(j, z) for j in range(128))

    def move(x, y):
        for h in range(128):
            if any(bool(y[j]) != bool(x[j ^ h]) for j in range(128)):
                continue
            for z in range(128):
                u0 = apply_p(x, h, z)
                if y == u0 or y == times(u0, -1):
                    return h, z
        raise AssertionError("No Pauli translation.")

    def options(x):
        return [zero] + [t for g in _translates_128(x) for t in g]

    rows = [x.split() for x in detail10_text.splitlines() if x.startswith("hit ")]
    assert [x[2] for x in rows] == ["1", "2"]
    parts = [original]
    for b, line in enumerate(rows, 1):
        assert line[1] == "10" and line[7] == "." * 128
        t = [vec(line[k + 3], c) for k, c in enumerate([2, 4, 4, 4])]
        t += [
            tuple(2 * int(line[11]) if j == int(line[10]) else 0 for j in range(128)),
            vec(line[9], 2 * int(line[8])),
        ]
        assert add(*t) == tuple(target[b])
        parts.append(t)
    assert not any(parts[2][0]) and all(any(y) for y in parts[1]) and all(any(y) for y in parts[2][1:])
    assert all(len({((4 * j) >> d) & 1 for j, x in enumerate(original[0]) if x}) == 2 for d in (2, 5, 8))
    for b in range(1, 3):
        for j in range(5):
            if any(parts[b][j]):
                move(original[j], parts[b][j])
    left = []
    for j in range(1, 5):
        a = apply_p(parts[2][j], *move(original[j], parts[1][j]))
        left.append((a, times(a, -1)))
    free = [options(parts[b][-1]) for b in (1, 2)]
    index = set(free[1])
    hits = 0
    for z in product(*left):
        res = add(tuple(target[3]), times(add(*z), -1))
        for y in free[0]:
            q = add(res, times(y, -1))
            if q in index:
                hits += 1
    assert hits == 0
    return list(map(len, free)), 2 ** len(left)


# --- Linear section selection & sieve input (from section.py & sieve.py) ---
SIGN = 1 << 18
ALL_SEC = (1 << 16384) - 1


def _label(x: int, z: int, s: int) -> int:
    return x + (z << 9) + (s << 18)


def _mul_pauli(a: int, b: int) -> int:
    assert dot(a >> 9, b & 511) == dot(b >> 9, a & 511)
    return a ^ b ^ (SIGN * dot(a >> 9, b & 511))


def _selected(u: int, v: int):
    a = _label(73, u & 511, 1 ^ (u >> 9))
    b = _label(146, v & 511, 1 ^ (v >> 9))
    return 0, a, b, _mul_pauli(a, b)


def _full(a: int) -> bool:
    return bool((a & 7) and (a & 56) and (a & 448))


def _typ(a: int) -> int:
    assert _full(a)
    z = (a >> 9) & 511
    if any(dot(a & k, z) for k in (7, 56, 448)):
        return 2
    return (a >> 18) ^ (sum(bool(z & k) for k in (7, 56, 448)) % 2)


def _compat(a: int, b: int) -> bool:
    if not _full(b) or not _full(a ^ b):
        return True
    k = _typ(a), _typ(b), _typ(_mul_pauli(a, b))
    return 0 not in k and 1 in k and 2 in k


def check_compatible_classes(classes):
    possible = []
    for j, u, v, _ in classes:
        if dot(73, u) or dot(146, v):
            continue
        g = _selected(u, v)
        passes = {_compat(g[a], g[b]) for a, b in combinations((1, 2, 3), 2)}
        assert len(passes) == 1
        if True in passes:
            possible.append(j)
    assert possible == [6, 12, 20]
    return possible


@cache
def _stab_embed(x, u: int, v: int):
    t = next(j for j, a in enumerate(x) if a)
    supp = [j for j, a in enumerate(x) if a]
    dirs = [0]
    for y in supp:
        if (y ^ t) not in dirs:
            dirs.extend([z ^ y ^ t for z in dirs])
    assert len(dirs) == len(supp)
    gs = [0]
    for h in dirs:
        for z in range(128):
            s = dot(t, z) ^ (x[t ^ h] != x[t])
            if any(x[i ^ h] != x[i] * (-1) ** (dot(i, z) ^ s) for i in supp):
                continue
            H = h << 2
            Z = z << 2
            Z |= dot(H, u & 511) ^ dot(Z, 73)
            Z |= (dot(H, v & 511) ^ dot(Z, 146)) << 1
            y = _label(H, Z, s)
            if y in gs:
                continue
            gs += [_mul_pauli(g, y) for g in gs]
    assert len(gs) == len(set(gs)) == 128
    for j, g in enumerate(gs):
        assert not (g & 3) and not dot(g & 511, g >> 9)
        assert all(_mul_pauli(g, gs[1 << r]) == gs[j ^ (1 << r)] for r in range(7))
        for a in _selected(u, v):
            _mul_pauli(g, a)
    return tuple(gs)


@cache
def _section_masks():
    masks = []
    small = (1 << 128) - 1
    for h in range(128):
        lo = sum(1 << t for t in range(128) if dot(h, t)) * (ALL_SEC // small)
        hi = sum(small << (128 * t) for t in range(128) if dot(h, t))
        row = (ALL_SEC ^ (lo | hi), lo & ~hi, hi & ~lo, lo & hi)
        assert sum(row) == ALL_SEC
        masks.append(row)
    return tuple(masks)


@cache
def _sections(y, u: int, v: int, first: int, second: int) -> int:
    g = _selected(u, v)
    masks = _section_masks()
    good = ALL_SEC
    for i, h in enumerate(_stab_embed(y, u, v)):
        if not i:
            continue
        for c, p in enumerate(g):
            z = _mul_pauli(h, p) ^ SIGN
            if not _compat(g[first], z) or not _compat(g[second], z):
                good &= ~masks[i][c]
        if not good:
            break
    return good


def _vectors(ms: int):
    while ms:
        bit = ms & -ms
        yield bit.bit_length() - 1
        ms ^= bit


@cache
def _bysign(y, u: int, v: int):
    gs = _stab_embed(y, u, v)
    basis = [gs[1 << j] for j in range(7)]
    table = {}
    for p in range(14):
        b = 1 << p
        h = sum((dot(k >> 11, b & 127) ^ dot((k >> 2) & 127, b >> 7)) << i for i, k in enumerate(basis))
        if not h or h in table:
            continue
        for t in list(table):
            table[t ^ h] = table[t] ^ b
        table[h] = b
    table[0] = 0
    assert len(table) == 128
    z = {}
    for h, b in table.items():
        col = tuple(y[k ^ (b & 127)] * (-1) ** dot(k, b >> 7) for k in range(128))
        for i, k in enumerate(basis):
            x = (k >> 2) & 127
            ph = dot(h, 1 << i) ^ (k >> 18)
            assert all(col[t ^ x] == col[t] * (-1) ** (ph ^ dot(k >> 11, t)) for t in range(128))
        z[h] = col
    assert len(set(z.values())) == 128
    return z


def generate_sieve_input(classes, cid: int, orbits_path: Path, dest_path: Path) -> int:
    _, u, v, _ = classes[cid]
    rows = [parse_frame_line(ln) for ln in orbits_path.read_text().splitlines() if ln.startswith(("orbit ", "solution "))]
    unique = {t for frame in rows for t in frame}
    index = {t: i for i, t in enumerate(sorted(unique))}
    total = 0
    with dest_path.open("w") as out:
        print(cid, len(rows), len(index), file=out)
        for k in range(4):
            print(*frommask(u ^ ((k & 1) << 9), v ^ ((k >> 1) << 9)), file=out)
        for r, k in index.items():
            table = _bysign(r, u, v)
            print(k, file=out)
            for h in range(128):
                print(*table[h], file=out)
        for j, r in enumerate(rows):
            f = sorted(r, key=lambda z: z.count(0))
            print(j, *[index[t] for t in f], file=out)
            for a, b in combinations((1, 2, 3), 2):
                ms = [list(_vectors(_sections(y, u, v, a, b))) for y in f]
                print(a, b, file=out)
                for g in ms:
                    print(len(g), *g, file=out)
                total += all(ms)
    return total


# --- Independent 276-case cross-check across all 92 orbits of {1, 5, 6, 20, 28} (from crosscheck.py) ---
def run_crosscheck(classes, work_dir: Path):
    def multiply(p, q):
        a, b, c = p
        x, z, s = q
        assert dot(b, x) == dot(z, a)
        return (a ^ x, b ^ z, c ^ s ^ dot(b, x))

    real_groups = {}
    for i, u, v, _ in classes:
        if dot(73, u) or dot(146, v):
            continue
        g = (73, u % 512, 1 - (u // 512))
        h = (146, v % 512, 1 - (v // 512))
        real_groups[i] = ((0, 0, 0), g, h, multiply(g, h))
    assert len(real_groups) == 12

    def target_vec(group, b):
        out = []
        for i in range(128):
            val = 0
            for j, (x, z, s) in enumerate(group):
                k = (i << 2) ^ x
                val += (-1) ** (s + dot(z, k) + dot(b, j)) * f_cube(k)
            out.append(val)
        return tuple(out)

    def column(c, txt):
        assert len(txt) == 128 and c
        return tuple(c * {".": 0, "+": 1, "-": -1}[t] for t in txt)

    def load_frames(i, group):
        result = []
        if i in (5, 28):
            coeffs = {5: (-2, -2, -1, -1, -8), 28: (-1, -1, -1, -1, -8)}[i]
            lines = (work_dir / f"all{i}.out").read_text().splitlines()
            words = [r.split()[-1] for r in lines if r.startswith("index ")]
            assert len(words) == 5
            result.append([column(c, w) for c, w in zip(coeffs, words)])
        else:
            for j, line in enumerate((work_dir / f"orbits{i}.txt").read_text().splitlines()):
                items = line.split()
                assert items[:2] == ["orbit", str(j)] and len(items) == 12
                result.append([column(int(c), w) for c, w in zip(items[2::2], items[3::2])])
        selected = target_vec(group, 0)
        assert all(tuple(map(sum, zip(*frame))) == selected for frame in result)
        return result

    @cache
    def stabilizers(y):
        support = [i for i, a in enumerate(y) if a]
        signs = defaultdict(list)
        for z, s in product(range(128), range(2)):
            signs[tuple(dot(i, z) ^ s for i in support)].append((z, s))
        out = []
        for j in support:
            h = j ^ support[0]
            ratios = tuple(int(y[i] != y[i ^ h]) for i in support)
            for z, s in signs[ratios]:
                assert not dot(h, z)
                assert all(y[i ^ h] == y[i] * (-1) ** (s + dot(i, z)) for i in range(128))
                out.append((h, z, s))
        assert len(set(out)) == len(out) == 128 and (0, 0, 0) in out
        return tuple(out)

    @cache
    def lifts_p(label, group):
        h, z, s = label
        x = 4 * h
        w = 4 * z
        for bit, (a, b, _) in enumerate(group[1:3]):
            w |= (dot(x, b) ^ dot(4 * z, a)) << bit
        assert not dot(x, w)
        return tuple(multiply((x, w, s), p) for p in group)

    def pattern(a, b, c):
        ab = multiply(a, b)
        row = (a, b, ab, c, multiply(a, c), multiply(b, c), multiply(ab, c))
        assert all((x & 7) and (x & 56) and (x & 448) for x, _, _ in row)
        return tuple(sorted(tuple(dot(x & mask, z) for x, z, _ in row) for mask in (7, 56, 448)))

    def third_labels(y):
        return (t for t in stabilizers(y) if ((t[0] << 2) & 292) == 292)

    lengths = {1: 24, 5: 1, 6: 63, 20: 3, 28: 1}
    solutions = {i: load_frames(i, real_groups[i]) for i in lengths}
    assert {i: len(v) for i, v in solutions.items()} == lengths

    local_exp = {
        (h, z): sum((1 - 2 * (k == 0)) * (1 - 2 * ((k ^ h) == 0)) * (-1) ** dot(k, z) for k in range(8))
        for h in range(8)
        for z in range(8)
    }

    @cache
    def expectation(p):
        x, z, s = p
        return (-1) ** s * prod(local_exp[(x >> i) & 7, (z >> i) & 7] for i in (0, 3, 6))

    @cache
    def pair_type(g, h):
        group = g, h, multiply(g, h)
        values = tuple(sorted(expectation(p) for p in group))
        counts = tuple(sorted(sum(dot(x & m, z) for x, z, _ in group) for m in (7, 56, 448)))
        return values, counts

    assert len({pair_type(g[1], g[2]) for g in real_groups.values()}) == 12

    # Part 1: Triple parity-pattern obstruction on classes 5, 20, 28
    profiles = set()
    for i, frames_i in solutions.items():
        group = real_groups[i]
        labels = {t for frame in frames_i for y in frame for t in third_labels(y)}
        for a, b in permutations(group[1:], 2):
            for label in labels:
                profiles.update(pattern(a, b, k) for k in lifts_p(label, group))
    assert len(profiles) == 230

    count_triple = 0
    for i in (5, 20, 28):
        group = real_groups[i]
        for frame in solutions[i]:
            for a, b in combinations((1, 2, 3), 2):
                found_obs = False
                for y in frame:
                    for t in third_labels(y):
                        failures = [
                            int(pattern(group[a], k, group[b]) not in profiles)
                            + 2 * int(pattern(group[b], k, group[a]) not in profiles)
                            for k in lifts_p(t, group)
                        ]
                        if all(failures):
                            found_obs = True
                            break
                    if found_obs:
                        break
                assert found_obs
                count_triple += 1
    assert count_triple == 15

    # Part 2: Independent separate-extension exclusion across all 276 cases
    def compatible(g, k, allowed):
        h = k[0]
        if any(((h >> j) & 7) in (0, (g[0] >> j) & 7) for j in (0, 3, 6)):
            return True
        return pair_type(g, (*k[:2], 1 ^ k[2])) in allowed

    @cache
    def translates_c(y):
        labels = [x + 128 * z for x, z, _ in stabilizers(y)]
        used = set()
        out = []
        for k in range(16384):
            if k in used:
                continue
            used.update(k ^ x for x in labels)
            x, z = k % 128, k // 128
            out.append((x, z, tuple(y[i ^ x] * (-1) ** dot(z, i) for i in range(128))))
        assert len(used) == 16384 and len(out) == 128
        return out

    @cache
    def affine(support):
        t = next(iter(support))
        span = {t}
        for j in support:
            if j not in span:
                span |= {x ^ t ^ j for x in span}
                if not span <= support:
                    return False
        return True

    monomials = [j for j in range(128) if j.bit_count() <= 2]
    evaluations = [sum(2 << k for k, b in enumerate(monomials) if (i & b) == b) for i in range(128)]

    def possible(v):
        counts = Counter(abs(x) for x in v if x)
        n = sum(counts.values())
        if not n:
            return True
        if (n & (n - 1)) or len(counts) > 2 or len(set(counts.values())) > 1:
            return False
        supp = frozenset(i for i, x in enumerate(v) if x)
        if not affine(supp):
            return False
        if len(counts) == 2:
            a = min(counts)
            if not affine(frozenset(j for j in supp if abs(v[j]) == a)):
                return False
        piv = {}
        for j in supp:
            row = evaluations[j] + int(v[j] < 0)
            while row > 1:
                r = row.bit_length()
                if r not in piv:
                    piv[r] = row
                    break
                row ^= piv[r]
            if row == 1:
                return False
        return True

    def exclude_class(i, remaining):
        group = real_groups[i]
        allowed = {pair_type(real_groups[j][1], real_groups[j][2]) for j in remaining}
        for j, g in real_groups.items():
            for a, c in combinations(g[1:], 2):
                assert compatible(a, (*c[:2], 1 ^ c[2]), allowed) == (j in remaining)

        @cache
        def alternatives(y, a, c):
            cases = []
            for t in stabilizers(y):
                options = [
                    j
                    for j, k in enumerate(lifts_p(t, group))
                    if compatible(group[a], k, allowed) and compatible(group[c], k, allowed)
                ]
                if not options:
                    return None
                cases.append((t[0], t[1], tuple(options)))
            return cases

        @cache
        def choices(y, a, c, b):
            tests = []
            for h, z, options in alternatives(y, a, c):
                bits = {dot(t, b) for t in options}
                if len(bits) == 1:
                    tests.append((h, z, bits.pop()))
            out = [(0,) * 128]
            for x, w, col in translates_c(y):
                if all((dot(x, z) ^ dot(w, h)) == s for h, z, s in tests):
                    out.extend((col, tuple(-v for v in col)))
            return out

        excluded = Counter()
        targets = [target_vec(group, b) for b in range(4)]
        for frame in solutions[i]:
            for a, c in combinations((1, 2, 3), 2):
                if not all(alternatives(y, a, c) for y in frame):
                    excluded["label"] += 1
                    continue
                tests = []
                for b in range(1, 4):
                    if dot(a, b) == dot(c, b):
                        continue
                    opts = [choices(y, a, c, b) for y in frame]
                    tests.append((prod(map(len, opts)), b, opts))
                assert len(tests) == 2
                for number, (_, b, opts) in enumerate(sorted(tests), 1):
                    hits = sum(
                        possible([t - sum(r) for t, r in zip(targets[b], zip(*rows))])
                        for rows in product(*opts)
                    )
                    if not hits:
                        excluded[number] += 1
                        break
                else:
                    raise AssertionError(f"Both outcomes passed in class {i}")
        assert sum(excluded.values()) == 3 * len(solutions[i])
        return sum(excluded.values())

    checked = 0
    for i in (5, 20, 28):
        checked += exclude_class(i, set(lengths))
    checked += exclude_class(6, {1, 6})
    checked += exclude_class(1, {1})
    assert checked == 276
    return len(profiles), count_triple, checked
