"""Stage 5: Non-circular phased extension exclusion across all 276 generator choices."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, permutations, product
from math import prod
from pathlib import Path

from ccz_classes import canonical, dot, phase
from ccz_orbits import f_cube


def run_extension_proof(classes, work_dir: Path):
    """Exclude every seven-term complex lift of the 92 rank-five orbits across {1, 5, 6, 20, 28}.

    Runs the phased separate-extension test in strictly non-circular order:
    classes {5, 20, 28} (all five rank-five classes allowed), then class 6 ({1, 6} allowed),
    then class 1 ({1} allowed). Also verifies the 230-pattern triple-measurement obstruction
    on classes {5, 20, 28}.
    """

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

    key_to_cid = {key: i for i, _, _, key in classes}
    type_to_cid = {pair_type(g[1], g[2]): i for i, g in real_groups.items()}
    assert len(type_to_cid) == 12

    def to_canon_op(p):
        x, z, s = p
        xyz = tuple(((x >> i) & 7) + 8 * ((z >> i) & 7) for i in (0, 3, 6))
        ph = sum(phase(b) for b in xyz)
        assert ph % 2 == 0
        return xyz + (s ^ ((ph // 2) & 1),)

    @cache
    def verified_pair_type(g, h):
        """Return pair_type(g, h) and assert exact agreement with ccz_classes.canonical."""
        assert not dot(g[0], g[1]) and not dot(h[0], h[1])
        assert dot(g[0], h[1]) == dot(g[1], h[0])
        pt = pair_type(g, h)
        ck = canonical(to_canon_op(g), to_canon_op(h))
        assert ck in key_to_cid and pt in type_to_cid
        assert key_to_cid[ck] == type_to_cid[pt], (g, h, pt, key_to_cid[ck], type_to_cid[pt])
        return pt

    # Primary non-circular phased separate-extension proof (handles complex 9-qubit terms)
    def compatible(g, k, allowed):
        h = k[0]
        if any(((h >> j) & 7) in (0, (g[0] >> j) & 7) for j in (0, 3, 6)):
            return True
        return verified_pair_type(g, (*k[:2], 1 ^ k[2])) in allowed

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
        """Necessary condition for v = Re(alpha * |psi>) for a complex 7-qubit stabilizer ray |psi>."""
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
        total_sums = 0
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
                for number, (cost, b, opts) in enumerate(sorted(tests), 1):
                    hits = sum(
                        possible([t - sum(r) for t, r in zip(targets[b], zip(*rows))])
                        for rows in product(*opts)
                    )
                    total_sums += cost
                    if not hits:
                        excluded[number] += 1
                        break
                else:
                    raise AssertionError(f"Both outcomes passed in class {i}")
        assert sum(excluded.values()) == 3 * len(solutions[i])
        return excluded["label"], excluded[1], excluded[2], total_sums

    # Strictly non-circular cascade: {5, 20, 28} -> {6} -> {1}
    expected_ext = {
        5: (0, 3, 0, 1485),
        20: (7, 2, 0, 126),
        28: (3, 0, 0, 0),
        6: (74, 113, 2, 78775),
        1: (3, 69, 0, 52281),
    }
    total_choices = 0
    total_sums = 0
    for cid, rem in (
        (5, set(lengths)),
        (20, set(lengths)),
        (28, set(lengths)),
        (6, {1, 6}),
        (1, {1}),
    ):
        res = exclude_class(cid, rem)
        assert res == expected_ext[cid], (cid, res)
        total_choices += res[0] + res[1] + res[2]
        total_sums += res[3]
    assert total_choices == 276 and total_sums == 132667

    # Independent triple-measurement parity-pattern obstruction on classes {5, 20, 28}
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
    return total_choices, total_sums, len(profiles), count_triple
