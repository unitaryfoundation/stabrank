"""Replay the seven-summand exclusion after the separate rigorous score census.

An ordered pair survives if each given column can occur without both being
killed by a single nontrivial Pauli or by a rank-64 recovery projector.
The lower bound for the score of the second column is supplied by the
independently proved Gram/residual inequality. --relaxed uses the same
universal 5206 cutoff for all scores and is useful as an external control.
"""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("membership", HERE / "review-projection-membership.py")
MEM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MEM)
SCORE_BOUND = {10000: 5206, 8000: 5507, 7200: 5633, 6800: 5697, 6400: 5761, 5920: 5841}


def binary_basis(labels):
    basis = []
    for raw in labels:
        x = int(raw)
        for v in basis:
            if x > (x ^ v):
                x ^= v
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return basis


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(relaxed):
    start = time.monotonic()
    codes = MEM.RecoveryCodes(4)
    first_path = HERE / "anchor-first-orbits.json"
    second_path = HERE.parent / "data" / "anchor-second-pool.npz"
    first = json.loads(first_path.read_text())["orbits"]
    with np.load(second_path, allow_pickle=False) as pool:
        generators, scores = pool["generators"], pool["score"]
    if len(first) != 18 or len(scores) != 1781248 or generators.shape != (len(scores), 8):
        raise ValueError("input census dimensions changed")
    records = []
    for aid, ray in enumerate(first):
        score_a = ray["fidelity_score_65536"]
        low = 5206 if relaxed else SCORE_BOUND[score_a]
        table_a = codes.forbidden(ray["generators"])
        available_a = table_a == -1
        surviving = []
        tested = 0
        for start_row in range(0, len(generators), 8192):
            rows = np.arange(start_row, min(len(generators), start_row + 8192))
            rows = rows[(scores[rows] <= score_a) & (scores[rows] >= low)]
            tested += len(rows)
            # Generators alone are a sound early rejection. Survivors must
            # then pass the complete signed subgroup of 255 nonidentity Paulis.
            rows = rows[np.all(available_a[generators[rows]], axis=1)]
            if len(rows):
                full = codes.signed_group_batch(generators[rows])
                surviving.extend(map(int, rows[np.all(available_a[full], axis=1)]))
        partners = []
        for b in surviving:
            table_b = codes.forbidden(generators[b].tolist())
            allowed = np.flatnonzero(available_a & (table_b == -1))
            unsigned = np.unique(allowed % codes.size)
            basis = binary_basis(unsigned)
            partners.append({"physical_index": b, "generators": list(map(int, generators[b])),
                             "score_65536": int(scores[b]), "allowed_signed_including_both_identities": len(allowed),
                             "allowed_unsigned_including_identity": len(unsigned),
                             "allowed_unsigned_binary_span_basis": basis,
                             "allowed_unsigned_binary_span_dimension": len(basis),
                             "remainder_pair_unsigned_intersection_dim_at_least": 16-len(basis)})
        records.append({"first_orbit": aid, "first_generators": ray["generators"], "first_score": score_a,
                        "second_floor": low, "physical_seconds_tested": tested,
                        "forbidden_signed": int(np.count_nonzero(~available_a)), "partners": partners})
    # A signed stabilizer group of a ray has unsigned dimension eight. In a
    # vector space of dimension <=14 two such groups meet in dimension >=2.
    # On the common subgroup their sign ratio is a character, hence has a
    # nonidentity in its kernel; this single check kills both rays.
    dims = Counter(p["allowed_unsigned_binary_span_dimension"] for r in records for p in r["partners"])
    return {
        "scope": "seven terms, conditional on the score inequalities, complete score pools, and chi(CS^3)=6",
        "inputs": {"first_orbits": filehash(first_path), "physical_seconds": filehash(second_path),
                   "recovery_code_table": filehash(HERE / "review-projection-codes-m4.json")},
        "score_floor_mode": "all 5206" if relaxed else "anchor dependent",
        "tested_ordered_physical_pairs": sum(r["physical_seconds_tested"] for r in records),
        "surviving_pairs": sum(dims.values()), "allowed_span_dimension_histogram": dims,
        "all_residual_pairs_excluded": all(d <= 14 for d in dims), "records": records,
        "seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--relaxed", action="store_true")
    args = ap.parse_args()
    result = replay(args.relaxed)
    output = HERE / ("review-projection-seven-relaxed.json" if args.relaxed else "review-projection-seven.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("records", "inputs")}))
