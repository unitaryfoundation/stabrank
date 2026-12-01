"""Verify pair projection receipts from physical basis actions, without orbit keys."""

import argparse
import csv
import hashlib
import io
import json
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[2] / "out"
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


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--orbits", type=Path, help="Compressed signed subgroup and witness-transform tables")
    ap.add_argument("--summary", type=Path)
    args = ap.parse_args()
    inputs = {k: args.out_dir / k for k in (
        "anchor-orbits.tsv", "pair-orbits.tsv", "pair-projection-receipts.tsv",
        "pair-projection-seeds.json")}
    snapshots = {k: path.read_bytes() for k, path in inputs.items()}
    hashes = {k: hashlib.sha256(b).hexdigest() for k, b in snapshots.items()}
    actions = physical_local_actions()
    controls(actions)
    first = {int(r["id"]): dense_ray(r, True) for r in read_rows(snapshots["anchor-orbits.tsv"])}
    pairs = read_rows(snapshots["pair-orbits.tsv"])
    receipts = read_rows(snapshots["pair-projection-receipts.tsv"])
    seeds = json.loads(snapshots["pair-projection-seeds.json"])
    allowed = {}
    archive = {}
    for label, row in seeds.items():
        if row["verdict"] != "rank >=4":
            continue
        proof = row["stdout"].splitlines()
        assert proof[0] == "rank >=4" and "actual_triples 0" in proof and "all_pairs 674160840" in proof
        assert row["decode"]["signed_generators"] == [row["first"], row["second"]]
        seed = subgroup(pauli(*row["first"]), pauli(*row["second"]))
        keys, transforms = actual_orbit(seed, actions)
        assert GROUP_SIZE % len(keys) == 0 and pack(seed) in keys
        allowed[label] = (seed, keys, transforms)
        archive["subgroups_" + label] = keys.astype("<u8")
        archive["transforms_" + label] = transforms.astype("<u4")
    if args.orbits is not None:
        np.savez_compressed(args.orbits, **archive)
    observed = set()
    verified = set()
    failures = []
    wrong_sign_controls = False
    for row in receipts:
        pair_id = int(row["pair_id"])
        label = row["key"]  # only selects a seed file entry; no orbit key is calculated
        if not 0 <= pair_id < len(pairs) or pair_id in observed or label not in allowed:
            failures.append([pair_id, "unknown pair/seed or repeated receipt"])
            continue
        observed.add(pair_id)
        g, h = (pauli(*(int(row[name+n]) for name in ("x", "z", "e"))) for n in ("1", "2"))
        group = subgroup(g, h)
        pair = pairs[pair_id]
        lhs = first[int(pair["first_orbit"])]
        rhs = dense_ray(pair)
        if not kills(g, lhs) or not kills(h, rhs):
            failures.append([pair_id, "advertised generator fails the dense negative-eigenvalue test"])
            continue
        source, keys, transforms = allowed[label]
        number = pack(group)
        pos = int(np.searchsorted(keys, number))
        if pos == len(keys) or keys[pos] != number:
            failures.append([pair_id, "actual signed subgroup absent from the named seed orbit"])
            continue
        if not dense_conjugation_matches(source, group, transforms[pos]):
            failures.append([pair_id, "dense 64-ket conjugation replay failed"])
            continue
        if not wrong_sign_controls:
            assert not kills(g ^ 1, lhs) and not kills(h ^ 1, rhs)
            wrong_sign_controls = True
        verified.add(pair_id)
    if hashes != {k: digest(path) for k, path in inputs.items()}:
        raise RuntimeError("The evidence changed during the audit. Re-run against the completed files.")
    distinct = len(np.unique(np.concatenate([info[1] for info in allowed.values()]))) if allowed else 0
    result = {
        "inputs_sha256": hashes,
        "group_transformations_per_seed": GROUP_SIZE,
        "certified_seed_labels_used_as_input": len(allowed),
        "distinct_physical_signed_subgroups_per_seed": {k: len(v[1]) for k, v in allowed.items()},
        "distinct_physical_signed_subgroups_in_union": distinct,
        "pair_representatives": len(pairs), "supplied_receipts": len(receipts),
        "verified_actual_eliminations_and_signed_conjugacies": len(verified),
        "individually_checked_pauli_eliminations": 2*len(verified),
        "direct_six_qubit_matrix_replays": 3*len(verified),
        "missing_or_unverified_pair_ids": sorted(set(range(len(pairs))) - verified),
        "receipt_failures": failures, "positive_and_negative_controls_passed": True,
        "wrong_eigenvalue_sign_rejected_on_first_real_pair": wrong_sign_controls,
        "scope": "Seed four-qubit rank verdicts and pair enumeration supplied; both eigenvalue eliminations and a concrete six-qubit (anti)unitary witness checked for every accepted receipt.",
    }
    if args.orbits is not None:
        result["physical_orbit_archive_sha256"] = digest(args.orbits)
    output = json.dumps(result, indent=2) + "\n"
    if args.summary is not None:
        args.summary.write_text(output)
    else:
        print(output, end="")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
