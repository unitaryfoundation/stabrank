"""Exact 2+2 Schmidt-code census for high CS-four stabilizer overlaps.

All bit coordinates are little endian. A signed Hermitian Pauli on n qubits is
encoded as (negative << (2*n)) | (x << n) | z with Y=iXZ. A score is 65536
times the squared overlap of the normalized stabilizer state and CS-four.
Run from any directory with the project's Python interpreter.
"""
from collections import Counter
from functools import cache
from itertools import combinations, product, permutations
from pathlib import Path
import json
import math
import time

import numpy as np


OUT = Path(__file__).resolve().parents[1] / "out"
MIN_SCORE = 5206          # worst Schur-complement threshold with Fmax=10000/65536
FIRST_SCORE = (5 * 65536 + 55) // 56
ROOT_REAL, ROOT_IMAG = (1,0,-1,0), (0,1,0,-1)


def parity(x):
    return x.bit_count() & 1


def symp(n, p, q):
    m = (1 << n) - 1
    return parity((((p >> n) & q) ^ ((q >> n) & p)) & m)


def multiply(n, p, q):
    """Product of commuting signed physical Hermitian Paulis."""
    m = (1 << n) - 1
    x, z = (p >> n) & m, p & m
    y, w = (q >> n) & m, q & m
    e = (x & z).bit_count() + (y & w).bit_count() + 2*parity(z & y) - ((x ^ y) & (z ^ w)).bit_count()
    assert e % 2 == 0
    return (p ^ q) ^ (((e // 2) & 1) << (2*n))


def generated(n, generators):
    group = [0]
    for p in generators:
        group += [multiply(n, p, q) for q in group]
    return group


def independent(n, group):
    span = {0}
    result = []
    for p in sorted(group):
        if p not in span:
            result.append(p)
            span.update(multiply(n, p, q) for q in list(span))
    return result


def rref_isotropic(n, d):
    for pivots in combinations(range(2*n), d):
        pivset = set(pivots)
        options = []
        for pivot in pivots:
            row = [1 << pivot]
            for col in range(pivot+1, 2*n):
                if col not in pivset:
                    row += [v ^ (1 << col) for v in row]
            options.append(row)
        for basis in product(*options):
            if not any(symp(n, p, q) for p, q in combinations(basis, 2)):
                yield basis


def signed_groups(n, d):
    signbit = 1 << (2*n)
    for basis in rref_isotropic(n, d):
        unsigned = generated(n, basis)
        for character in range(1 << d):
            yield tuple(sorted(p ^ (signbit * parity(j & character)) for j, p in enumerate(unsigned)))


def act(n, p, y):
    m = (1 << n) - 1
    x, z = (p >> n) & m, p & m
    return y ^ x, (2*(p >> (2*n)) + (x & z).bit_count() + 2*parity(z & y)) % 4


def group_state(n, group):
    """Unnormalized phase exponents of a pure codeword; -1 is a zero entry."""
    for y in range(1 << n):
        real, imag = [0] * (1 << n), [0] * (1 << n)
        for p in group:
            z, e = act(n, p, y)
            real[z] += ROOT_REAL[e]
            imag[z] += ROOT_IMAG[e]
        vals = list(zip(real,imag))
        scale = next((abs(r)+abs(i) for r,i in vals if r or i),0)
        if scale:
            phases = {(scale*ROOT_REAL[j],scale*ROOT_IMAG[j]): j for j in range(4)}
            phases[0,0] = -1
            return tuple(phases[v] for v in vals)
    raise ValueError("empty stabilizer ray")


def target(n):
    return tuple(sum(((y >> i) & 3) == 3 for i in range(0, n, 2)) % 4 for y in range(1 << n))


def expectations(n):
    t = target(n)
    result = []
    for p in range(2 << (2*n)):
        r = i = 0
        for y, ty in enumerate(t):
            z, e = act(n, p, y)
            a = (ty - t[z] + e) % 4
            r += ROOT_REAL[a]
            i += ROOT_IMAG[a]
        assert i == 0
        result.append(r)
    return result


def coordinate_map(perms, swap):
    def action(y):
        a, b = perms[0][y & 3], perms[1][y >> 2]
        return (b | (a << 2)) if swap else (a | (b << 2))
    perm = tuple(map(action, range(16)))
    phase = tuple((int(y & 3 == 3) + int(y >> 2 == 3)) % 4 for y in range(16))
    return perm, tuple((phase[perm[y]] - phase[y]) % 4 for y in range(16))


@cache
def side_pauli_maps():
    paulis = {}
    for p in range(512):
        paulis[tuple(act(4, p, y) for y in range(16))] = p
    maps = []
    perms = list(permutations(range(4)))
    identity = tuple(range(4))
    moves = [coordinate_map((p, identity), False) for p in (perms[6], (1,2,3,0))]
    moves.append(coordinate_map((identity, identity), True))
    for perm, gauge in moves:
        images = []
        for p in range(512):
            column = [None] * 16
            for y in range(16):
                dest, e = act(4, p, y)
                column[perm[y]] = perm[dest], (e + gauge[dest] - gauge[y]) % 4
            images.append(paulis[tuple(column)])
        maps.append(tuple(images))
    identity_map = tuple(range(512))
    all_maps = [identity_map]
    ids = {identity_map: 0}
    for a in all_maps:
        for g in maps:
            b = tuple(g[p] for p in a)
            if b not in ids:
                ids[b] = len(all_maps)
                all_maps.append(b)
    assert len(all_maps) == 1152
    return all_maps


def logical_frame(group):
    """Unsigned logical X,Z in the centralizer of a signed 4q code."""
    central = [p for p in range(256) if all(not symp(4, p, q) for q in group)]
    axes = []
    while len(central) > len(group):
        p = next(q for q in central if (q & 255) not in {s & 255 for s in group})
        q = next(q for q in central if symp(4, p, q))
        axes.append((p, q))
        central = [r for r in central if not symp(4, p, r) and not symp(4, q, r)]
    return axes


def lift_logical(n, axes, label):
    """One signed logical Pauli specified in an encoded frame, including Y phases."""
    k = len(axes)
    x = (label >> k) & ((1 << k) - 1)
    z = label & ((1 << k) - 1)
    total_x = total_z = 0
    e = (x & z).bit_count() + 2*(label >> (2*k))
    for j, bitset in enumerate((x, z)):
        for h, axis in enumerate(axes):
            if (bitset >> h) & 1:
                p = axis[j]
                a, b = p >> n, p & ((1 << n) - 1)
                e += (a & b).bit_count() + 2*parity(total_z & a)
                total_x ^= a
                total_z ^= b
    e -= (total_x & total_z).bit_count()
    assert e % 2 == 0
    return (total_x << n) | total_z | (((e // 2) & 1) << (2*n))


def frame_projection(group, axes):
    pure = (*independent(4, group), *(q for p, q in axes))
    v = group_state(4, generated(4, pure))
    vectors = [v]
    for p, q in axes:
        mates = []
        for col in vectors:
            w = [-1] * 16
            for y, c in enumerate(col):
                z, e = act(4, p, y)
                w[z] = (e+c) % 4 if c >= 0 else -1
            mates.append(w)
        vectors += mates
    t = target(4)
    inner = [[sum(component[(b-a)%4] for a,b in zip(w,t) if a >= 0) for w in vectors]
             for component in (ROOT_REAL,ROOT_IMAG)]
    return np.asarray(inner,dtype=np.int64), sum(c >= 0 for c in v)


def split_label(k, p):
    m = (1 << k) - 1
    return (((p >> (2*k)) & m) << k) | (p & m), (((p >> (3*k)) & m) << k) | ((p >> k) & m), p >> (4*k)


def combine(k, left, right, sign=0):
    m = (1 << k) - 1
    return (((left & m) | ((right & m) << k)) |
            ((((left >> k) & m) | (((right >> k) & m) << k)) << (2*k)) |
            ((sign ^ (left >> (2*k)) ^ (right >> (2*k))) << (4*k)))


@cache
def choi_states(k):
    if k == 0:
        return [(0,)], np.ones((1,1), dtype=np.int64), np.zeros((1,1), dtype=np.int64), np.ones(1, dtype=np.int64)
    groups, coeffs = [], []
    for g in signed_groups(2*k, 2*k):
        if any(p and (0 in split_label(k, p)[:2]) for p in g):
            continue
        groups.append(g)
        coeffs.append(group_state(2*k, g))
    assert len(groups) == (24 if k == 1 else 11520)
    v = np.array(coeffs,dtype=np.int8)
    r, i = (np.where(v < 0,0,np.array(c,dtype=np.int64)[v % 4]) for c in (ROOT_REAL,ROOT_IMAG))
    return groups, r, i, np.sum(v >= 0, axis=1)


def side_census(k):
    d = 4-k
    ex = expectations(4)
    groups = {g: sum(ex[p] for p in g) for g in signed_groups(4, d)}
    hist = Counter(groups.values())
    den = 16 << d
    max_p = max(hist)
    eligible = {g for g, mass in groups.items() if mass * max_p * 65536 >= MIN_SCORE * den**2 * (1 << k)}
    lookup = {}
    reps = []
    maps = side_pauli_maps()
    for g in sorted(eligible):
        if g in lookup:
            continue
        orbit = {}
        for j, trans in enumerate(maps):
            h = tuple(sorted(trans[p] for p in g))
            orbit.setdefault(h, j)  # rep -> physical h
        assert orbit.keys() <= eligible
        i = len(reps)
        for h, j in orbit.items():
            assert h not in lookup
            lookup[h] = (i,j)
        axes = logical_frame(g)
        vec, support = frame_projection(g, axes)
        mass = int(np.sum(vec*vec))
        assert mass * den == groups[g] * support * 16
        reps.append(dict(group=g, axes=axes, size=len(orbit), transforms=tuple(orbit.values()), code_mass=groups[g],
                         vec=vec, support=support))
    assert set(lookup) == eligible
    return reps, lookup, dict(den=den, histogram=dict(sorted(hist.items())), eligible=len(eligible),
                              n_orbits=len(reps), max_p=max_p)


def lift_group(k, a, b, choi):
    generators = [combine(4, p, 0) for p in independent(4, a["group"])]
    generators += [combine(4, 0, p) for p in independent(4, b["group"])]
    for p in independent(2*k, choi):
        l, r, sign = split_label(k, p)
        generators.append(combine(4, lift_logical(4, a["axes"], l), lift_logical(4, b["axes"], r), sign))
    assert len(generators) == 8
    return generators


@cache
def signed_expectation8():
    e = expectations(2)
    vals = []
    for p in range(1 << 17):
        x, z = (p >> 8) & 255, p & 255
        vals.append((-1 if p >> 16 else 1) * math.prod(
            e[((x >> b) & 3)*4 + ((z >> b) & 3)] for b in (0,2,4,6)))
    return vals


def write_physical_pool(record, catalog):
    n = record["n_high"]
    generators = np.empty((n,8), dtype=np.uint32)
    scores_out = np.empty(n, dtype=np.uint16)
    counter = 0
    maps = np.asarray(side_pauli_maps(), dtype=np.uint32)
    e = signed_expectation8()
    for k, i, j, a, b, indices, scores in catalog:
        cg = choi_states(k)[0]
        seed_rows = np.array([lift_group(k, a, b, cg[z]) for z in indices], dtype=np.uint32)
        for row, score in zip(seed_rows.tolist(), scores[indices].tolist()):
            # Physical target in the original convention: sum of integer Pauli expectations.
            assert sum(e[p] for p in generated(8, row)) == score
        la, rb, s = split_label(4, seed_rows)
        left = maps[np.asarray(a["transforms"])][:,la]
        right = maps[np.asarray(b["transforms"])][:,rb]
        for reverse in range(1 + (i != j)):
            if reverse:
                block = combine(4, right[None,:,:,:], left[:,None,:,:], s)
            else:
                block = combine(4, left[:,None,:,:], right[None,:,:,:], s)
            flat = block.reshape(-1,8)
            generators[counter:counter+len(flat)] = flat
            scores_out[counter:counter+len(flat)] = np.broadcast_to(scores[indices], block.shape[:-1]).ravel()
            counter += len(flat)
    assert counter == n
    assert Counter(map(int, scores_out)) == record["rays_by_score"]
    data_dir = OUT.parent / "data"
    np.savez_compressed(data_dir / "anchor-second-pool.npz", generators=generators, score=scores_out)
    print("wrote", n, "physical rows", flush=True)


def census():
    start = time.monotonic()
    total = Counter()
    summary = {}
    catalog = []
    for k in range(5):
        reps, _, side = side_census(k)
        summary[k] = side
        if not reps:
            print(k, side, flush=True)
            continue
        cg, real, imag, weight = choi_states(k)
        freq = Counter()
        for i, a in enumerate(reps):
            for j in range(i, len(reps)):
                b = reps[j]
                ar, ai = a["vec"]
                br, bi = b["vec"]
                rz = np.kron(br, ar) - np.kron(bi, ai)  # left uses least significant bits
                iz = np.kron(br, ai) + np.kron(bi, ar)
                nr = real @ rz + imag @ iz
                ni = real @ iz - imag @ rz
                num = (nr*nr + ni*ni) * 256
                den = a["support"] * b["support"] * weight
                assert np.all(num % den == 0)
                scores = num // den
                indices = np.flatnonzero(scores >= MIN_SCORE)
                if not len(indices):
                    continue
                counts = Counter(map(int, scores[indices]))
                mass = a["size"] * b["size"] * (1 if i == j else 2)
                for score, mult in counts.items():
                    freq[score] += mult * mass
                catalog.append((k, i, j, a, b, indices, scores))
        side["rays_by_score"] = dict(sorted(freq.items(), reverse=True))
        side["n_high"] = sum(freq.values())
        side["n_first"] = sum(c for f,c in freq.items() if f >= FIRST_SCORE)
        total.update(freq)
        print("k", k, "codes", side["eligible"], "orbits", side["n_orbits"],
              "rays", sum(freq.values()), "first", side["n_first"], flush=True)
    record = dict(score_scale=65536, min_score=MIN_SCORE, first_score=FIRST_SCORE,
                  n_high=sum(total.values()), n_first=sum(c for f,c in total.items() if f >= FIRST_SCORE),
                  by_k=summary, rays_by_score=dict(sorted(total.items(), reverse=True)),
                  seconds=time.monotonic()-start)
    (OUT / "anchor-census.json").write_text(json.dumps(record, indent=2)+"\n")
    return record, catalog


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical", action="store_true")
    args = parser.parse_args()
    record, catalog = census()
    if args.physical:
        write_physical_pool(record, catalog)
