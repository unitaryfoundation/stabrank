"""Enumerate the nine bad T^5 branches and their lifts. See t7_branch.md."""
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product
from pathlib import Path
import argparse
import ctypes as ct
import time

import numpy as np
import t7_lower as lower
from t7_lower import P, UNITS, E, O, require

_V_ZERO = (0, 0)
_V_ONE = (1, 0)
_V_PHASES = (_V_ONE, (0, 1), (-1, 0), (0, -1))


def _v_bits(value, n):
    if not isinstance(value, str) or len(value) != n or set(value) - {"0", "1"}:
        raise ValueError(f"expected a {n}-bit string")
    return int(value[::-1], 2)


def _v_expand(state, n):
    offset = _v_bits(state["h"], n)
    generators = [_v_bits(row, n) for row in state["G"]]
    linear = state["L"]
    k = len(generators)
    if k > n or len(linear) != k or any(type(x) is not int or not 0 <= x < 4 for x in linear):
        raise ValueError("invalid generator count or linear phase")
    pairs = set()
    for a, b in state["Q"]:
        if type(a) is not int or type(b) is not int or not 0 <= a <= b < k or (a, b) in pairs:
            raise ValueError("invalid quadratic phase pair")
        pairs.add((a, b))
    vector = [_V_ZERO] * (1 << n)
    support = [offset]
    for generator in generators:
        support += [x ^ generator for x in support]
    if len(set(support)) != len(support):
        raise ValueError("dependent support generators")
    for mask, x in enumerate(support):
        phase = sum(value for j, value in enumerate(linear) if (mask >> j) & 1)
        phase += 2 * sum((mask >> a) & (mask >> b) & 1 for a, b in pairs)
        vector[x] = _V_PHASES[phase % 4]
    return vector


def _v_target_columns(n):
    even, odd = [_V_ZERO] * (1 << n), [_V_ZERO] * (1 << n)
    for x in range(1 << n):
        weight = x.bit_count()
        column = odd if weight % 2 else even
        column[x] = _V_PHASES[(weight // 2) % 4]
    return even, odd


def _v_eliminate(entry, pivot, factor, head, previous):
    a, b = entry
    c, d = pivot
    e, f = factor
    g, h = head
    rn = a * c - b * d - e * g + f * h
    in_ = a * d + b * c - e * h - f * g
    u, v = previous
    norm = u * u + v * v
    real, rrem = divmod(rn * u + in_ * v, norm)
    imag, irem = divmod(in_ * u - rn * v, norm)
    if rrem or irem:
        raise ArithmeticError("inexact Bareiss division")
    return real, imag


def _v_verify(witness, n):
    states = witness["states"]
    columns = [_v_expand(state, n) for state in states]
    matrix = [list(row) for row in zip(*columns, *_v_target_columns(n), strict=True)]
    rank = 0
    previous = _V_ONE
    for col in range(len(states)):
        pivot_index = next(
            (i for i in range(rank, len(matrix)) if matrix[i][col] != _V_ZERO), None
        )
        if pivot_index is None:
            continue
        matrix[rank], matrix[pivot_index] = matrix[pivot_index], matrix[rank]
        head = matrix[rank]
        pivot = head[col]
        for row in matrix[rank + 1 :]:
            factor = row[col]
            for j in range(col + 1, len(row)):
                row[j] = _v_eliminate(row[j], pivot, factor, head[j], previous)
            row[col] = _V_ZERO
        rank += 1
        previous = pivot
    valid = all(row[-2:] == [_V_ZERO, _V_ZERO] for row in matrix[rank:])
    return len(states), rank, valid


def rref(a, prime=P):
    a = np.array(a, dtype=np.int64)
    p = []
    for j in range(a.shape[1]):
        k = len(p)
        h = np.flatnonzero(a[k:, j])
        if len(h):
            u = k + h[0]
            a[[k, u]] = a[[u, k]]
            row = a[k] * pow(int(a[k, j]), -1, prime) % prime
            a = (a - a[:, j, None] * row) % prime
            a[k] = row
            p.append(j)
    return a[:len(p)], p


def spans(rows, target):
    a, p = rref(rows)
    return len(p) == len(rows) and not np.any((target - target[:, p] @ a) % P)


def linear_spaces(n):
    spaces = [([0], [])]
    seen = {frozenset([0])}
    for space, basis in spaces:
        yield space, basis
        for x in range(1, 1 << n):
            if x not in space:
                new = space + [y ^ x for y in space]
                key = frozenset(new)
                if key not in seen:
                    seen.add(key)
                    spaces.append((new, basis + [x]))


@cache
def dictionary(n):
    rays = []
    for space, basis in linear_spaces(n):
        k = len(basis)
        charts = np.arange(1 << k)
        generators = [(charts >> j) & 1 for j in range(k)]
        quad = [x & y for x, y in combinations(generators, 2)]
        patterns = np.zeros((1, len(space)), dtype=np.int64)
        for x in generators + quad:
            patterns = np.concatenate([patterns, patterns + 2*x])
        for x in generators:
            patterns = np.concatenate([patterns, patterns + x])
        values = np.array(UNITS)[patterns % 4]
        covered = set()
        for h in range(1 << n):
            if h in covered:
                continue
            s = [h ^ x for x in space]
            covered.update(s)
            a = np.zeros((len(values), 1 << n), dtype=np.int64)
            a[:, s] = values
            rays.append(a)
    a = np.concatenate(rays)
    ids = {x.tobytes(): i for i, x in enumerate(a)}
    require(len(ids) == len(a) == {3: 1080, 4: 36720}[n], "dictionary")
    return a, ids


def norm(a):
    leading = a[np.arange(len(a)), (a != 0).argmax(axis=1)]
    require(np.all(np.isin(leading, UNITS)), "non-unit")
    inv = sum((leading == u) * UNITS[-j] for j, u in enumerate(UNITS))
    return a * inv[:, None] % P


def chart(n, check):
    """Rows are unnormalized bras of a single Clifford basis, + then -."""
    x, z, neg = check
    pivot = (x or z) & -(x or z)
    d = 1 << n
    a = np.zeros((d, d), dtype=np.int64)
    for j in range(d):
        i = j % (d//2)
        y = (i & (pivot-1)) | ((i & -pivot) << 1)
        bit = (j >= d//2) ^ neg ^ ((y & z).bit_count() & 1)
        if x:
            a[j, y] = 1
            a[j, y ^ x] = UNITS[(2*bit - (x & z).bit_count()) % 4]
        else:
            a[j, y | (pivot if bit else 0)] = 1
    return a


def split(target, check):
    n = target.shape[1].bit_length() - 1
    u = chart(n, check)
    return np.split(target @ u.T % P, 2, axis=1)


TARGET = np.array([E, O])
# Signed Pauli orbit representatives, in elimination order. A choice affects
# runtime, never scope: the final direct search covers the surviving dictionary.
STAGES = {
    (4, 0): [32, 50, 94, 100, 352, 288, 289, 96, 97, 116, 291, 34, 48],
    (2, 2): [194, 96, 34, 52, 224, 238, 62, 86, 350, 258, 260, 112, 94, 95, 290, 480, 286, 482, 32, 46, 190, 192, 318, 319, 206, 36, 50, 222, 240, 288, 289, 352],
    (1, 1): [190, 222, 70, 102, 72, 208, 192, 206, 64, 42],
    (1, 3): [94, 359, 50, 290, 34, 118, 110, 102, 42, 30],
    (2, 0): [70, 72, 102, 190, 193, 206, 208, 224, 238, 104, 222, 240],
    (2, 1): [158, 382, 38, 40, 478, 480, 70, 74, 128, 146, 190, 195, 222, 224, 238, 240, 389, 176, 102, 104, 160, 161, 130],
    (2, 3): [190, 207, 102, 70, 192, 96, 94, 95, 222, 224],
    (3, 1): [38, 43, 126, 160, 265, 286, 414, 164, 290, 32, 56, 174, 296, 40, 41, 46, 50, 34],
    (4, 1): [94, 100, 286, 303, 292, 308, 34, 48, 350, 352, 356],
}



class Branch:
    def __init__(self, key):
        self.key = key
        a, b = key
        self.check = ((1<<a)-1, ((1<<b)-1)<<a, 0)
        self.visible, self.hidden = split(TARGET, self.check)


def generators(a, b):
    """Induce the physical symmetries on the visible chart, up to global phase."""
    flip = (1 << a) - 1
    z = ((1 << b) - 1) << a
    ops = [(k, 0, 0) for k in range(4) if k+1 not in (a, a+b)]
    ops.extend((-1, 1 << k, 0) for k in range(a+b, 5))
    ops.extend((-1, 3 << k, 0) for k in range(a, a+b-1))
    if a % 2 == 0 or b:
        ops.append((-1, 1 << a if a % 2 else 0, 1))
    for k, mask, parity in ops:
        perm, phase = [], []
        for y in range(16):
            x = 2*y
            e = -(x & mask).bit_count() + 2 * parity * x.bit_count()
            x ^= mask
            if k >= 0 and ((x >> k) ^ (x >> (k+1))) & 1:
                x ^= 3 << k
            if x & 1:
                e += 2 * (x & z).bit_count()
                x ^= flip
            perm.append(x >> 1)
            phase.append(e % 4)
        yield np.array(perm), np.array(phase)


def pauli(g):
    x, z, b = g
    return np.array([((x & z).bit_count()+2*(b+(z & j).bit_count())) % 4 for j in range(16)])


CHECKS = [(x, z, b) for x, z, b in product(range(16), range(16), range(2)) if x or z]


def actions(branch):
    rays, ids = dictionary(4)
    idx = np.arange(16)
    lookup = {(g[0], tuple(pauli(g))): j for j, g in enumerate(CHECKS)}
    for perm, phase in generators(*branch.key):
        def apply(a):
            out = np.empty_like(a)
            out[:, perm] = a * np.array(UNITS)[phase] % P
            return out
        require(spans(branch.visible, apply(branch.visible)), "symmetry of target")
        ray_map = np.array([ids[v.tobytes()] for v in norm(apply(rays))])
        signed = []
        for g in CHECKS:
            x = g[0]
            e = np.empty(16, dtype=int)
            e[perm] = (pauli(g) + phase[idx ^ x] - phase) % 4
            dx = perm[idx ^ x] ^ perm
            require(np.all(dx == dx[0]), "Pauli shift")
            signed.append(lookup[dx[0], tuple(e)])
        require(len(set(ray_map)) == len(rays) and len(set(signed)) == 510, "group action")
        yield ray_map, np.array(signed)


def orbits(ops, size):
    seen = set()
    for i in range(size):
        if i in seen:
            continue
        queue = [i]
        seen.add(i)
        for j in queue:
            for op in ops:
                k = int(op[j])
                if k not in seen:
                    seen.add(k)
                    queue.append(k)
        yield queue


def pointer(a):
    require(a.dtype == np.int64 and a.flags.c_contiguous, "array layout")
    return a.ctypes.data_as(ct.c_void_p)


def project_rows(r):
    lead = r[np.arange(len(r)), (r != 0).argmax(axis=1)]
    unique, back = np.unique(lead, return_inverse=True)
    inv = np.array([pow(int(u), -1, P) if u else 0 for u in unique])
    return r * inv[back, None] % P, inv[back]


def fibers(ids, check):
    """Index all still allowed rays by visible image. Keep relative phase."""
    rays, _ = dictionary(4)
    _, lookup = dictionary(3)
    left, right = split(rays[ids], check)
    v, scale = project_rows(left)
    choices = defaultdict(list)
    dark = {}
    for j, i in enumerate(ids):
        if scale[j]:
            choices[lookup[v[j].tobytes()]].append((int(i), right[j]*scale[j] % P))
        else:
            key = project_rows(right[j:j+1])[0][0].tobytes()
            require(key in lookup and key not in dark, "invisible chart")
            dark[key] = int(i)
    return choices, dark


def coefficients(rows, target):
    k = len(rows)
    w, piv = rref(np.column_stack([rows, np.eye(k, dtype=np.int64)]))
    require(len(piv) == k and max(piv) < rows.shape[1], "dependent basis")
    c = target[:, piv] @ w[:, -k:] % P
    require(np.array_equal(c @ rows % P, target), "failed span")
    return c


def hidden_rays(r):
    """Index nonzero residuals that are two multiples of a fourth-root table."""
    idx = np.arange(len(r))
    a = r[idx, (r[:, 0] == 0).all(axis=1).astype(int)]
    j = (a != 0).argmax(axis=1)
    s = a[idx, j]
    keep = np.flatnonzero(s)
    # Reject most residuals before doing modular inversions.
    t = s[keep, None]
    z = a[keep]
    it = t * UNITS[1] % P
    mask = ((z == 0) | (z == t) | (z == P-t) | (z == it) | (z == P-it)).all(axis=1)
    keep = keep[mask]
    b = r[keep, :, j[keep]]
    match = np.all((b[:, :, None]*a[keep, None, :] - r[keep]*s[keep, None, None]) % P == 0,
                   axis=(1, 2))
    keep = keep[match]
    return zip(keep, project_rows(a[keep])[0])


def extend_small(branch, bases, check, allowed):
    """Lift all 3-qubit bases for one signed representative."""
    rays, _ = dictionary(3)
    target, hidden = split(branch.visible, check)
    options, dark = fibers(allowed, check)
    tests = 0
    results = set()
    for base in bases:
        c = coefficients(rays[base], target)
        lists = [options[i] for i in base]
        if not all(lists) or not dark:
            continue
        sizes = [len(g) for g in lists]
        parts = [c[:, j, None] * np.array([y for i, y in g])[:, None, :] % P
                 for j, g in enumerate(lists)]
        total = int(np.prod(sizes))
        tests += total
        for start in range(0, total, 16384):
            keys = np.unravel_index(np.arange(start, min(start+16384, total)), sizes)
            r = (hidden - sum(part[k] for part, k in zip(parts, keys))) % P
            for row, y in hidden_rays(r):
                i = dark.get(y.tobytes())
                if i is None:
                    continue
                found = [g[k[row]][0] for g, k in zip(lists, keys)] + [i]
                results.add(tuple(sorted(found)))
    return results, tests


def symmetric_bases(branch, results, ops):
    rays, _ = dictionary(4)
    covered = set()
    reps = []
    for base in sorted(results):
        if base in covered:
            continue
        require(spans(rays[list(base)], branch.visible), "invalid five-ray basis")
        queue = [base]
        covered.add(base)
        for item in queue:
            for op in ops:
                new = tuple(sorted(int(op[i]) for i in item))
                if new not in covered:
                    covered.add(new)
                    queue.append(new)
        reps.append(min(queue))
    return sorted(reps), covered


def direct(branch, lib, allowed, ray_orbits):
    """Project modulo the target and two anchors. Test every rank-five fiber."""
    d = dictionary(4)[0][allowed]
    anchors = np.array([i for i, j in enumerate(allowed) if ray_orbits[j] == j], dtype=np.int64)
    out = np.empty((2000000, 5), dtype=np.int64)
    trials = np.zeros(1, dtype=np.int64)
    t = np.ascontiguousarray(branch.visible)
    count = lib.direct(pointer(d), pointer(t), len(d), pointer(anchors), len(anchors),
                       pointer(out), len(out), pointer(trials))
    require(count >= 0, f"incomplete residual search {count}")
    results = {tuple(map(int, row)) for row in allowed[out[:count]]}
    print("direct", len(anchors), trials[0], count, len(results), flush=True)
    return results


def census(branch, lib):
    v, _ = dictionary(4)
    d, _ = dictionary(3)
    ray_ops, check_ops = zip(*actions(branch))
    owners = {j: o[0] for o in orbits(ray_ops, len(v)) for j in o}
    classes = {o[0]: o for o in orbits(check_ops, len(CHECKS))}
    allowed = np.arange(len(v))
    out = np.empty((10000, 4), dtype=np.int64)
    results = set()
    totals = np.zeros(4, dtype=np.int64)
    for key in STAGES[branch.key]:
        orb = classes[key]
        check = CHECKS[key]
        t = np.ascontiguousarray(split(branch.visible, check)[0])
        nr = lib.bases(pointer(d), pointer(t), pointer(out), len(out))
        require(nr >= 0, "incomplete projection")
        found, tests = extend_small(branch, out[:nr], check, allowed) if nr else (set(), 0)
        totals += [len(orb), nr, tests, len(found)]
        results.update(found)
        for g in orb:
            x, z, neg = CHECKS[g]
            a = v[allowed]
            fixed = np.all(a*np.array(UNITS)[pauli(CHECKS[g])] % P ==
                           (P-a[:, np.arange(16) ^ x]) % P, axis=1)
            allowed = allowed[~fixed]
        print(key, len(orb), nr, tests, len(found), len(allowed), flush=True)
    print("staged checks, bases, tests, hits", *totals, flush=True)
    require(all(np.array_equal(np.sort(op[allowed]), allowed) for op in ray_ops),
            "remainder not closed under symmetry")
    results.update(direct(branch, lib, allowed, owners))
    reps, covered = symmetric_bases(branch, results, ray_ops)
    print("branch", len(results), len(reps), len(covered))
    return reps, covered


def planted():
    """One of the compatible completions from t7_lower, rotated to -XXXX."""
    rows = [*lower.rays()[[32, 115, 124, 176]]]
    for phase in ("0xx2x33xx33x2xx00xx2x11xx11x2xx0", "01101221122101101001033003301001"):
        rows.append([UNITS[int(c)] if c != "x" else 0 for c in phase])
    # C on sites 0,1 and exchange sites 3,4 sends -YYXIX to -XXXXI.
    result = np.empty((6, 32), dtype=np.int64)
    for x in range(32):
        y = (x ^ 3) ^ (24 if ((x >> 3) ^ (x >> 4)) & 1 else 0)
        result[:, y] = np.array(rows)[:, x] * UNITS[-(x & 3).bit_count()] % P
    return norm(result)


@cache
def qa_state(code):
    active = [j for j, e in enumerate(code) if e >= 0]
    h = active[0]
    basis = []
    span = [0]
    for x in active:
        if x ^ h not in span:
            basis.append(x ^ h)
            span += [y ^ x ^ h for y in span]
    l = [code[h ^ a] for a in basis]
    pairs = [[i, j] for i, j in combinations(range(len(basis)), 2)
             if (code[h ^ basis[i] ^ basis[j]] - l[i] - l[j]) % 4 == 2]
    bits = lambda x: f"{x:05b}"[::-1]
    state = dict(h=bits(h), G=list(map(bits, basis)), L=l, Q=pairs)
    require(_v_expand(state, 5) == [_V_PHASES[e] if e >= 0 else _V_ZERO for e in code],
            "QArena encoding")
    return state


def verified(rows, expected=True):
    codes = [lower.phase_code(x) for x in rows]
    require(None not in codes, "nonstabilizer lift")
    codes = tuple(sorted(codes))
    states = [qa_state(c) for c in codes]
    result = _v_verify(dict(n=5, states=states), 5)
    require(result[2] == expected and result[:2] == (6, 6), "T-5 exact check")
    return codes


@cache
def extensions(i):
    ray = dictionary(4)[0][i]
    z = np.arange(16)
    base = {bytes(np.zeros(16, dtype=np.int64))}
    for x, mask in product(range(16), repeat=2):
        u = (ray * np.where(np.bitwise_count(z & mask) & 1, P-1, 1) % P)[z ^ x]
        for phase in UNITS:
            base.add((u * phase % P).tobytes())
    require(len(base) == 65, "Pauli orbit")
    return np.frombuffer(b"".join(sorted(base)), dtype=np.int64).reshape(65, 16)


def inverse_chart(branch, rows):
    u = chart(5, branch.check)
    return project_rows(rows @ u % P)[0]


@cache
def dark_index():
    rays, _ = dictionary(4)
    return {sum((UNITS.index(y)+1) << (3*j) for j, y in enumerate(x) if y): i
            for i, x in enumerate(rays)}


def small_data(branch, v, choices):
    """Recompute from Gaussian representatives; do not reduce F_P residues mod q."""
    for q, root in [(5,2),(13,5),(17,4),(29,12),(37,6)]:
        require(root*root % q == q-1, "small prime root")
        def convert(rows):
            return sum((rows == u) * pow(root, i, q) for i, u in enumerate(UNITS))
        a = convert(v)
        w, piv = rref(np.column_stack([a, np.eye(5, dtype=np.int64)]), q)
        if piv[-1] >= 16:
            continue
        vis, hid = np.split(convert(TARGET) @ convert(chart(5, branch.check)).T % q, 2, axis=1)
        coeff = vis[:, piv] @ w[:, -5:] % q
        require(np.array_equal(coeff @ a % q, vis), "small solve")
        terms = convert(choices)[:, :, :, None] * coeff.T[:, None, None, :] % q
        return q, np.ascontiguousarray(terms), np.ascontiguousarray(hid.T)
    raise ValueError("no full-rank reduction")


def lift(branch, lib, base, slow=False):
    """Try every 65^5 assignment via one of two exact meet-in-the-middle joins."""
    size = 65
    rays, _ = dictionary(4)
    v = rays[list(base)]
    c = coefficients(v, branch.visible)
    choices = np.array([extensions(i)[:size] for i in base])
    parts = choices[:, :, :, None] * c.T[:, None, None, :] % P
    hidden = np.ascontiguousarray(branch.hidden.T)
    out = np.empty((100000, 6), dtype=np.int64)
    stats = np.zeros(1, dtype=np.int64)
    parts = np.ascontiguousarray(parts)
    args = (pointer(parts), pointer(hidden), size, pointer(out), len(out), pointer(stats))
    q = None
    if slow:
        count = lib.lift(*args)
    else:
        q, small, sh = small_data(branch, v, choices)
        count = lib.sieve(*args, pointer(small), pointer(sh), q)
    require(count >= 0, "lift capacity")
    hits = []
    for row in out[:count]:
        dark = dark_index().get(int(row[5]))
        if dark is None:
            continue
        y = choices[np.arange(5), row[:5]]
        a = np.column_stack([v, y])
        a = np.vstack([a, np.r_[np.zeros(16, dtype=np.int64), rays[dark]]])
        hits.append(verified(inverse_chart(branch, a)))
    return hits, int(stats[0]), count, q


# Representatives, expanded bases, successful representatives, lifts,
# incompatible lifts, compatible sparse lifts, 222 and 1122 profiles.
EXPECTED = {
    (1, 1): (34, 752, 30, 326, 310, 16, 0, 0),
    (1, 3): (34, 752, 30, 326, 310, 16, 0, 0),
    (2, 0): (3, 48, 3, 407, 331, 30, 37, 9),
    (2, 1): (54, 512, 16, 364, 348, 16, 0, 0),
    (2, 2): (2377, 26552, 1640, 13601, 6600, 624, 4657, 1720),
    (2, 3): (1663, 26420, 534, 2306, 2290, 16, 0, 0),
    (3, 1): (44, 312, 32, 408, 392, 16, 0, 0),
    (4, 0): (1378, 9616, 453, 7566, 4602, 350, 2069, 545),
    (4, 1): (2566, 10610, 447, 2478, 2446, 32, 0, 0),
}


def controls(lib):
    branch = Branch((4, 0))
    plant = planted()
    codes = verified(plant)
    wrong = plant.copy()
    wrong[-1, 1::2] = (-wrong[-1, 1::2]) % P
    verified(wrong, expected=False)

    vis, _ = split(plant, branch.check)
    vis, _ = project_rows(vis)
    d, ids = dictionary(4)
    base = tuple(sorted(ids[row.tobytes()] for row in vis if row.any()))
    require(base == (265, 18555, 20336, 20392, 28520), "planted visible rays")
    # Direct quotient search on exactly the planted dictionary and a negative
    # control with one term replaced by the first computational vector.
    for sample, hit in [(base, True), ((0, *base[1:]), False)]:
        found = direct(branch, lib, np.array(sample), {x: x for x in sample})
        require(found == ({base} if hit else set()), "direct control")

    three, table = dictionary(3)
    out = np.empty((10000, 4), dtype=np.int64)
    check = CHECKS[43]
    t = np.ascontiguousarray(split(branch.visible, check)[0])
    nr = lib.bases(pointer(three), pointer(t), pointer(out), len(out))
    projected, _ = project_rows(split(d[list(base)], check)[0])
    planted_ids = tuple(sorted(table[x.tobytes()] for x in projected if x.any()))
    require(nr == 232 and planted_ids in set(map(tuple, out[:nr])), "three-qubit control")
    require(lib.bases(pointer(three), pointer(three[:2]), pointer(out), len(out)) == -2,
            "a rank-two branch must not be treated as rank four")
    found, _ = extend_small(branch, np.array([planted_ids]), check, np.array(base))
    require(found == {base}, "planted small lift")

    fast, _, shape, _ = lift(branch, lib, base)
    slow, _, reference, _ = lift(branch, lib, base, slow=True)
    require(shape == reference == 64 and len(fast) == 40 and codes in fast
            and sorted(fast) == sorted(slow), "full lift controls")
    print("Controls passed, planted basis recovered among 40 verified lifts", flush=True)
    return base


def profile(codes, masses):
    groups = [lower.stabilizers(code) for code in codes]
    if not all(lower.compatible(g, h) for g, h in combinations(groups, 2)):
        return "incompatible"
    rows = np.array([[UNITS[e] if e >= 0 else 0 for e in code] for code in codes])
    c = coefficients(rows, TARGET)
    dirs = Counter(tuple(map(int, row)) for row in project_rows(c.T)[0])
    require((0, 0) not in dirs, "zero coefficient")
    if max(dirs.values()) >= 3:
        return "sparse"
    require(all(x == 1 and y in UNITS for x, y in dirs), "unexpected coefficient direction")
    require(all((z & ~x).bit_count() % 2 == 0 for g in groups for x, z, _ in g),
            "odd diagonal check")
    multiplicities = sorted(dirs.values())
    require(multiplicities in ([2, 2, 2], [1, 1, 2, 2]), "profile")
    # Lift the small coefficients to Z[i]/4 and explicitly replay both
    # columns as integer identities. Report 4 times the normalized E weight.
    small = {(a + b*UNITS[1]) % P: (a, b) for a, b in product(range(-8, 9), repeat=2)}
    parts = np.array([[small[int(x)*4 % P] for x in col] for col in c], dtype=np.int64)
    re, im = parts[:, :, 0], parts[:, :, 1]
    def components(a):
        return (a == 1).astype(int) - (a == P-1), (a == UNITS[1]).astype(int) - (a == UNITS[3])
    u, v = components(rows)
    f, g = components(TARGET)
    require(np.array_equal(re @ u - im @ v, 4*f) and np.array_equal(re @ v + im @ u, 4*g),
            "integral coefficients")
    weights = (re[0]**2 + im[0]**2) * np.count_nonzero(rows, axis=1)
    require(set(weights) <= {64, 128}, "weight")
    heavy = [tuple(row) for row in project_rows(c.T)[0][weights == 128]]
    require(len(set(heavy)) == len(heavy), "equal-direction heavy pair")
    masses[len(heavy)] += 1
    return "".join(map(str, multiplicities))


def run(branch, lib, plant_base):
    reps, covered = census(branch, lib)
    if branch.key == (4, 0):
        require(plant_base in covered, "planted basis missing from orbit expansion")
    stats, primes, masses = Counter(), Counter(), Counter()
    for base in reps:
        hits, matches, shape, q = lift(branch, lib, base)
        primes[q] += 1
        stats["matches"] += matches
        stats["shape"] += shape
        stats["lifts"] += len(hits)
        stats["success"] += bool(hits)
        for codes in hits:
            stats[profile(codes, masses)] += 1
    summary = (len(reps), len(covered), stats["success"], stats["lifts"],
               stats["incompatible"], stats["sparse"], stats["222"], stats["1122"])
    print("finished", branch.key, summary, "primes", dict(primes), "heavy", dict(masses),
          "joins", stats["matches"], "phase tables", stats["shape"], flush=True)
    require(summary == EXPECTED[branch.key], "census counts")


def support_orbits():
    """Enlarge one linear support per orbit, close under adjacent transpositions."""
    pending = {frozenset([0])}
    for k in range(8):
        nxt = set()
        while pending:
            s = min(pending, key=lambda x: tuple(sorted(x)))
            orbit = {s}
            queue = [s]
            for t in queue:
                for j in range(6):
                    u = frozenset(x ^ (3 << j) if ((x >> j) ^ (x >> (j+1))) & 1
                                  else x for x in t)
                    if u not in orbit:
                        queue.append(u)
                        orbit.add(u)
            pending.difference_update(orbit)
            basis = []
            space = [0]
            for x in sorted(s):
                if x not in space:
                    basis.append(x)
                    space += [y ^ x for y in space]
            require(len(basis) == k and set(space) == s, "support chart")
            yield basis, space, len(orbit)
            for x in range(1, 128):
                if x not in s:
                    nxt.add(s.union(y ^ x for y in s))
        pending = nxt


def mass_bounds(lib):
    # Computational ray and the line {0,3}. On the latter the positive
    # XX or YY check occurs for either sign of the real relative phase.
    for space, expected in [([0], [128, 128]), ([0, 3], [128, 0])]:
        b = np.zeros(5, dtype=np.int64)
        lib.scan(pointer(np.array(space, dtype=np.int64)), len(space)-1, 0, pointer(b))
        require(b[:2].tolist() == expected, "mass controls")
    b = np.zeros(5, dtype=np.int64)
    counts = Counter()
    reps = cases = 0
    for basis, space, mult in support_orbits():
        k = len(basis)
        reps += 1
        counts[k] += mult
        shifts = {sum(((x & y).bit_count() % 2) << j for j, y in enumerate(basis))
                  for x in space}
        chart_rows = np.array(space, dtype=np.int64)
        for low in range(1 << k):
            if low != min(low ^ z for z in shifts):
                continue
            n = lib.scan(pointer(chart_rows), k, low, pointer(b))
            require(n == 1 << (k*(k+1)//2), "phase count")
            cases += n
    print("mass", reps, cases, b.tolist(), flush=True)
    require(list(counts.values()) == [1, 127, 2667, 11811, 11811, 2667, 127, 1],
            "binary subspaces")
    require((reps, cases) == (148, 290854173), "support or phase count")
    require(b.tolist() == [169*16, 40*16, 200*16, 116*16, 80*16], "plane mass")
    require((2*8192 - 2*int(b[0]) - 6*int(b[1]))**2 * 128 > 87 * 8192**2,
            "two positive atoms still possible")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lib", type=Path, help="path to the compiled t7_branch dynamic library")
    ap.add_argument("keys", nargs="*", help="branch labels such as 40 22, default all nine")
    args = ap.parse_args()
    keys = [tuple(map(int, x)) for x in args.keys] or list(STAGES)
    require(set(keys) <= set(STAGES) and len(keys) == len(set(keys)), "branch selection")
    require(set(STAGES) == set(EXPECTED), "incomplete schedule")
    lower.check_constants()
    lib = ct.CDLL(str(args.lib.resolve()))
    start = time.monotonic()
    mass_bounds(lib)
    plant_base = controls(lib)
    for key in keys:
        print("starting", key, flush=True)
        run(Branch(key), lib, plant_base)
        print(f"elapsed {time.monotonic()-start:.1f}s", flush=True)
    print(f"PASS {len(keys)} of 9 branches")


if __name__ == "__main__":
    main()
