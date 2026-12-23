"""Verify pair projection receipts from physical basis actions, without orbit keys."""

import csv
import io
import subprocess
from functools import lru_cache
from itertools import permutations, product

import numpy as np
from census import require
from decoder import decode_branch


LABELS = tuple(permutations(range(4)))
BLOCKS = tuple(permutations(range(3)))
THREE_LABELS = np.array(list(product(range(24), repeat=3)), dtype=np.int16)
N_LOCAL = len(THREE_LABELS)
INDEX = np.arange(64, dtype=np.int16)
WEIGHT = np.array([int(x).bit_count() for x in INDEX], dtype=np.int16)
TARGET = sum(((INDEX >> (2*d)) & 3) == 3 for d in range(3))
GROUP_SIZE = 2*len(BLOCKS)*N_LOCAL


def pauli(x, z, sign):
    if not (0 <= x < 64 and 0 <= z < 64 and sign in (1, -1)):
        raise ValueError((x, z, sign))
    return (x << 7) | (z << 1) | int(sign < 0)


def phase_table():
    # A column of a Pauli, labeled by the input ket u, has a single entry
    # at u xor x. Store its phase exponent modulo four.
    entries = np.arange(8192, dtype=np.int16)[:, None]
    x = entries >> 7
    z = (entries >> 1) & 63
    return ((WEIGHT[x & z] + 2*WEIGHT[z & INDEX] + 2*(entries & 1)) % 4).astype(np.int8)


PHASE = phase_table()


def subgroup(g, h):
    """Recover the signed product from the action on physical basis kets."""
    if g >> 1 == 0 or h >> 1 == 0 or g >> 1 == h >> 1:
        raise ValueError("The generators must be nonidentity and independent.")
    xg, xh = g >> 7, h >> 7
    gh = (PHASE[h] + PHASE[g, INDEX ^ xh]) % 4
    hg = (PHASE[g] + PHASE[h, INDEX ^ xg]) % 4
    if not np.array_equal(gh, hg):
        raise ValueError("The generators do not commute.")
    prod = (g ^ h) & ~1
    if (int(gh[0]) - int(PHASE[prod, 0])) % 4 == 2:
        prod |= 1
    assert np.array_equal(gh, PHASE[prod])
    return tuple(sorted((g, h, prod)))


def pack(group):
    return int(group[0]) | (int(group[1]) << 13) | (int(group[2]) << 26)


def physical_local_actions():
    """Read each conjugate from all four computational-basis matrix columns."""
    actions = np.empty((2, 24, 16, 3), dtype=np.int16)
    for a, perm_id in product(range(2), range(24)):
        sig = 1 - 2*a
        perm = LABELS[perm_id]
        c = [int(perm[u] == 3) - sig*int(u == 3) for u in range(4)]
        for x, z in product(range(4), repeat=2):
            src = pauli(x, z, 1)
            out_x = perm[x] ^ perm[0]
            assert all(perm[u ^ x] == (perm[u] ^ out_x) for u in range(4))
            wanted = [(sig*int(PHASE[src, u]) + c[u ^ x] - c[u]) % 4 for u in range(4)]
            matches = []
            for out_z, sign in product(range(4), (1, -1)):
                candidate = pauli(out_x, out_z, sign)
                if wanted == [int(PHASE[candidate, perm[u]]) for u in range(4)]:
                    matches.append((out_x, out_z, int(sign < 0)))
            only, = matches
            actions[a, perm_id, 4*x+z] = only
    return actions


def actual_orbit(triple, actions):
    """List all transforms, deduplicate only identical three-operator sets."""
    all_images = np.empty(GROUP_SIZE, dtype=np.int64)
    for a in range(2):
        local = []
        for p in triple:
            blocks = []
            for src in range(3):
                x = (p >> (7 + 2*src)) & 3
                z = (p >> (1 + 2*src)) & 3
                blocks.append(actions[a, THREE_LABELS[:, src], 4*x+z])
            local.append(blocks)
        for perm_id, destinations in enumerate(BLOCKS):
            images = []
            for p, blocks in zip(triple, local):
                image = np.full(N_LOCAL, p & 1, dtype=np.int64)
                for dest, entries in zip(destinations, blocks):
                    image ^= entries[:, 2]
                    image |= entries[:, 0].astype(np.int64) << (7 + 2*dest)
                    image |= entries[:, 1].astype(np.int64) << (1 + 2*dest)
                images.append(image)
            lo, mid, hi = np.sort(images, axis=0)
            first = (len(BLOCKS)*a + perm_id)*N_LOCAL
            all_images[first:first+N_LOCAL] = lo | (mid << 13) | (hi << 26)
    return np.unique(all_images, return_index=True)


@lru_cache(maxsize=8192)
def dense_transform(index):
    outer, local = divmod(index, N_LOCAL)
    anti, perm_id = divmod(outer, len(BLOCKS))
    sig = 1 - 2*anti
    physical = np.zeros(64, dtype=np.int16)
    for src, dest in enumerate(BLOCKS[perm_id]):
        perm = np.array(LABELS[THREE_LABELS[local, src]], dtype=np.int16)
        physical |= perm[(INDEX >> (2*src)) & 3] << (2*dest)
    c = (TARGET[physical] - sig*TARGET) % 4
    assert len(np.unique(physical)) == 64
    assert np.array_equal((sig*TARGET + c) % 4, TARGET[physical] % 4)
    return physical, c, sig


def dense_conjugation_matches(source, dest, index):
    """Check the three complete six-qubit matrices of the returned conjugator."""
    physical, c, sig = dense_transform(int(index))
    matched = set()
    for p in source:
        after = physical[INDEX ^ (p >> 7)]
        phase = (sig*PHASE[p] + c[INDEX ^ (p >> 7)] - c) % 4
        choices = [q for q in dest if np.array_equal(after, physical ^ (q >> 7))
                   and np.array_equal(phase, PHASE[q, physical])]
        if len(choices) != 1:
            return False
        matched.add(choices[0])
    return matched == set(dest)


def read_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode()), delimiter="\t"))


def dense_ray(row, first=False):
    prefix = "_phase" if first else ""
    s = int(row["support_hex"], 16)
    lo = int(row["low" + prefix + "_hex"], 16)
    hi = int(row["high" + prefix + "_hex"], 16)
    assert s and not ((lo | hi) & ~s)
    return np.array([((lo >> j) & 1) + 2*((hi >> j) & 1) if (s >> j) & 1 else -1
                     for j in range(64)], dtype=np.int16)


def kills(p, ray):
    # Check s(u xor x) = -(eP)(u xor x,u) s(u), including its zero support.
    translated = ray[INDEX ^ (p >> 7)]
    support = ray >= 0
    return np.array_equal(support, translated >= 0) and np.array_equal(
        translated[support], (ray[support] + PHASE[p, support] + 2) % 4)


def controls(actions):
    assert tuple(actions[1, 0, 4]) == (1, 2, 0)  # CZ K : X -> XZ(other)
    assert tuple(actions[1, 0, 5]) == (1, 3, 1)  # CZ K : Y -> -YZ(other)
    g, h = pauli(3, 0, 1), pauli(0, 3, 1)
    assert pauli(3, 3, -1) in subgroup(g, h)  # XX ZZ = -YY
    assert subgroup(g, h) == subgroup(h, pauli(3, 3, -1))
    try:
        subgroup(pauli(1, 0, 1), pauli(0, 1, 1))
    except ValueError:
        pass
    else:
        raise AssertionError("The anticommuting control was accepted.")
    zero = np.full(64, -1, dtype=np.int16)
    zero[0] = 0
    assert kills(pauli(0, 1, -1), zero) and not kills(pauli(0, 1, 1), zero)
    zero[1] = 1
    assert kills(pauli(1, 1, -1), zero) and not kills(pauli(1, 1, 1), zero)
    same = subgroup(pauli(0, 1, 1), pauli(0, 2, 1))
    keys, transforms = actual_orbit(same, actions)
    assert len(keys) == 12  # arbitrary label in one of three blocks
    for key, transform in zip(keys, transforms):
        dest = tuple((int(key) >> j) & 8191 for j in (0, 13, 26))
        assert dense_conjugation_matches(same, dest, transform)
    separate = subgroup(pauli(0, 1, 1), pauli(0, 4, 1))
    assert pack(separate) not in keys






def gaussian_times(v, c):
    return np.stack((v[:, 0]*c[:, 0] - v[:, 1]*c[:, 1],
                     v[:, 0]*c[:, 1] + v[:, 1]*c[:, 0]), axis=1)


def validate_logical_target(decoded, generators):
    # Sum the four signed subgroup matrices on the unnormalized physical target
    # and replay the Clifford as explicit operations on pairs of Gaussian ints.
    roots = np.array([[1,0],[0,1],[-1,0],[0,-1]], dtype=np.int64)
    target = roots[TARGET % 4]
    v = target.copy()
    for p in subgroup(*generators):
        term = gaussian_times(target, roots[PHASE[p]])
        v += term[INDEX ^ (p >> 7)]
    for name, *bits in decoded["circuit_in_order"]:
        bit = 1 << bits[0]
        if name == "H":
            flipped = v[INDEX ^ bit]
            v = np.where(((INDEX & bit) == 0)[:, None], v + flipped, flipped - v)
        elif name == "Sdg":
            sel = (INDEX & bit) != 0
            v[sel] = np.stack((v[sel, 1], -v[sel, 0]), axis=1)
        else:
            other = 1 << bits[1]
            if name == "CX":
                permutation = INDEX ^ np.where(INDEX & bit, other, 0)
            elif name == "SWAP":
                swap = ((INDEX & bit) != 0) != ((INDEX & other) != 0)
                permutation = INDEX ^ np.where(swap, bit | other, 0)
            else:
                raise ValueError(name)
            v = v[permutation]
    sel = (INDEX & 3) == decoded["fixed_two_low_bits_value"]
    require(np.all(v[~sel] == 0), "Decoded projection has leakage")
    primitive = np.array(decoded["primitive_amplitudes"], dtype=np.int64)
    divisor = np.broadcast_to(decoded["common_gaussian_divisor"], primitive.shape)
    require(np.array_equal(v[sel], 4*gaussian_times(primitive, divisor)), "Decoded 16 Gaussian entries")
    max_norm = int(np.max(np.sum(primitive**2, axis=1)))
    require(0 < max_norm < 256, "Hadamard bound for finite-field rank lifting")
    return primitive, max_norm



def verify(work, rank, receipt_builder, reference):
    """Derive the signed orbits and witnesses, then replay each witness on basis kets."""
    actions = physical_local_actions()
    controls(actions)
    allowed = {}
    seeds = {}
    orbit_file = work / "signed-subgroups.tsv"
    with orbit_file.open("w") as stream:
        for label in sorted(reference, key=int):
            generators = reference[label]
            decoded = decode_branch(*map(tuple, generators))
            signed = [pauli(*p) for p in generators]
            primitive, _ = validate_logical_target(decoded, signed)
            target = work / f"seed-{label}.txt"
            target.write_text("".join(f"{a} {b}\n" for a, b in primitive))
            stdout = subprocess.run([rank, target], check=True, capture_output=True, text=True).stdout
            lines = [s for s in stdout.splitlines() if not s.startswith("seconds ")]
            require(lines[0]=="rank >=4" and "actual_triples 0" in lines and
                    "all_pairs 674160840" in lines, f"Rank of reference {label}")
            seed = subgroup(*signed)
            keys, transforms = actual_orbit(seed, actions)
            require(pack(seed) in keys and GROUP_SIZE % len(keys)==0, "Signed orbit does not contain seed")
            allowed[label] = seed, keys, transforms
            seeds[label] = {"generators":generators, "target":primitive.tolist(), "rank":lines[0]}
            for key in keys:
                stream.write(f"{int(key)} {label}\n")
    require(len(allowed)==9, "Expected nine reference targets")
    first_file, pair_file = work/"anchor-orbits.tsv", work/"pair-orbits.tsv"
    receipt_file = work/"pair-projection-receipts.tsv"
    with receipt_file.open("w") as stream:
        subprocess.run([receipt_builder, orbit_file, first_file, pair_file], stdout=stream, check=True)
    first = {int(r["id"]):dense_ray(r, True) for r in read_rows(first_file.read_bytes())}
    pairs = read_rows(pair_file.read_bytes())
    verified = set()
    for row in read_rows(receipt_file.read_bytes()):
        j = int(row["pair_id"])
        require(0<=j<len(pairs) and j not in verified, "Duplicate or out-of-range witness")
        g, h = [pauli(*(int(row[name+i]) for name in ("x","z","e"))) for i in ("1","2")]
        lhs, rhs = first[int(pairs[j]["first_orbit"])], dense_ray(pairs[j])
        require(kills(g,lhs) and kills(h,rhs), "Incorrect signed annihilator")
        if not verified:
            require(not kills(g^1,lhs) and not kills(h^1,rhs), "Wrong-sign control")
        dest = subgroup(g,h)
        seed, keys, transforms = allowed[row["key"]]
        packed = pack(dest)
        pos = int(np.searchsorted(keys, packed))
        require(pos < len(keys) and keys[pos]==packed and dense_conjugation_matches(seed,dest,transforms[pos]),
                "Signed physical conjugacy fails")
        verified.add(j)
    require(verified==set(range(13187))-{5735} and len(pairs)==13187, "Joint-Pauli coverage")
    return seeds, sorted(verified)
