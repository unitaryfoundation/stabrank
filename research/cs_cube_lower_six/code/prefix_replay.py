"""Rebuild the CS cube prefix proof through every double-Pauli receipt."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from itertools import combinations, product
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import sympy


CODE = Path(__file__).resolve().parent
OUT = CODE.parent / "out"
OVERLAPS = CODE / "overlap_anchors"
PAULIS = CODE / "double_pauli"
PYTHON = Path(sys.executable)
UPPER = OUT / "prefix-replay-upper-six.json"
UPPER_HASH = "f5239442e55de91e35daab342768e05ec612f4269511af5a5af2a7ad6247affd"
FULL_SECOND_HASH = "5c573b025636da3d84d25828186ae45ff6b4b2e7f247243e103b4a0961c9a0a0"
CXX_FILES = {
    "census": OVERLAPS / "census.cpp",
    "firsts": CODE / "anchor_orbits.cpp",
    "seconds": OVERLAPS / "complete_seconds.cpp",
    "pairs": CODE / "pair_orbits.cpp",
    "find_three": CODE / "pauli_branches" / "find_three.cpp",
    "all_double_triples": CODE / "copy_product" / "check_all_anchors.cpp",
}
PYTHON_DEPS = (
    "prefix_replay.py", "overlap_anchors/supports.py", "overlap_anchors/verify.py",
    "overlap_anchors/verify_seconds.py", "ternary_rotation.py", "rotation_orbit_support.py",
    "copy_product/span_fusion.py", "copy_product/double_classes.py", "pauli_branches/verify.py",
    "low_fidelity_gram.py", "local_pauli_visibility.py",
    "local_pauli_visibility_identities.py", "double_pauli/decode.py", "double_pauli/physical_audit.py",
)
EVIDENCE = (
    "prefix-replay-upper-six.json", "overlap-anchors.json", "overlap-anchors.zip",
    "anchor-orbits.tsv", "second-anchor-counts.tsv", "low-fidelity-gram.json",
    "full-second-anchor-counts.tsv", "full-second-anchor-check.json", "pair-orbits.tsv",
    "pair-orbit-counts.tsv", "pauli-branch-four.json", "local-pauli-visibility.json",
    "local-pauli-visibility-identities.json", "all_anchors.txt", "double_triples_full.json",
    "pair-projection-seeds.json", "pair-projection-receipts.tsv", "pair-physical-audit.json",
)
PROOF_NOTES = (
    "out/prefix-replay.md", "out/prefix-replay.json", "out/pairwise-pauli.md",
    "out/two-full-terms-audit.md", "out/local-pauli-visibility-analytic.md",
    "out/low-fidelity-gram.md", "out/full-second-anchors.md",
    "out/pauli-branch-four.md", "code/double_pauli/physical_audit.md",
)
ROOTS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.int64)
LABELS = np.arange(64, dtype=np.int64)
T_PHASE = np.array([0, 0, 0, 1], dtype=np.int64)
TARGET = ROOTS[sum(T_PHASE[(LABELS >> shift) & 3] for shift in (0, 2, 4))]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def compare_file(work, name):
    actual, expected = sha(work / name), sha(OUT / name)
    require(actual == expected, f"Archive mismatch: {name}")
    return actual


def run(args, stdout=None):
    if stdout is None:
        proc = subprocess.run(args, text=True, capture_output=True)
    else:
        with stdout.open("w") as stream:
            proc = subprocess.run(args, text=True, stdout=stream, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f"{args[0]} exited {proc.returncode}\n{proc.stderr}")
    return proc.stdout, proc.stderr


def census(work):
    # Reuse the independent affine-orbit and dense calibration driver, using
    # the included byte-identical upstream witness instead of another checkout.
    sys.path.insert(0, str(OVERLAPS))
    verify = load("prefix_census", OVERLAPS / "verify.py")
    check_file = "overlap-anchors.json"
    require(sha(UPPER) == UPPER_HASH, "Upstream six-term calibration witness changed")
    verify.WITNESS = UPPER
    previous = sys.argv
    try:
        sys.argv = [str(OVERLAPS / "verify.py"), "--checker", str(work / "census"),
                    "--output", str(work / check_file), "--archive", str(work / "overlap-anchors.zip")]
        verify.main()
    finally:
        sys.argv = previous
    got, archived = read_json(work / check_file), read_json(OUT / check_file)
    for key in ("results", "one_copy_dense_result", "official_witness_direct_overlaps",
                "listing_uncompressed_sha256", "single_copy_maximizers_phase_exponents_4_for_zero"):
        require(got[key] == archived[key], f"Six-qubit census differs at {key}")
    with zipfile.ZipFile(work / "overlap-anchors.zip") as new, zipfile.ZipFile(OUT / "overlap-anchors.zip") as old:
        require(set(new.namelist()) == set(old.namelist()), "Anchor archive members differ")
        for member in sorted(new.namelist()):
            require(new.read(member) == old.read(member), f"Different bytes in {member}")
        (work / "anchors.tsv").write_bytes(new.read("anchors.tsv"))
    run([PYTHON, OVERLAPS / "supports.py", "3", "direct"], work / "supports.txt")
    run([work / "firsts", work / "supports.txt", work / "anchors.tsv", work / "second-anchor-counts.tsv"],
        work / "anchor-orbits.tsv")
    source_hashes = {k: compare_file(work, k) for k in ("anchor-orbits.tsv", "second-anchor-counts.tsv")}
    orbits = rows(work / "anchor-orbits.tsv")
    tab = got["results"]["3"]
    selected = [r for r in orbits if int(r["fidelity_over_4096"]) > 424]
    require(len(orbits) == 44 and len(selected) == 32 and len(set(r["id"] for r in orbits)) == 44,
            "First orbit counts")
    return {"all_six_qubit_rays": tab["ray_count"], "anchors_above_one_tenth": tab["at_least_one_tenth"],
            "direct_and_orbit_histograms_checked": True, "first_orbits": len(orbits),
            "anchor_table_sha256": got["listing_uncompressed_sha256"], "byte_identical_files": source_hashes,
            "qualifying_orbits_after_gram": len(selected),
            "qualifying_physical_firsts": sum(int(r["orbit_size"]) for r in selected)}


def low_gram(work):
    impl = load("prefix_low_gram", CODE / "low_fidelity_gram.py")
    impl.OUT = work
    grams = impl.gram_test()
    scores, points, checked, hits = impl.target_test()
    rebuilt = dict(gram_choices=4096, surviving_gram_phases=[list(g) for g in grams],
                   scores=scores, gaussian_values=points, tuples_tested=checked, exact_fits=hits)
    require(rebuilt == read_json(OUT / "low-fidelity-gram.json"), "Gram enumeration disagrees")
    require(7*64**2 < 183**2, "The orthogonal-edge bound must exceed 265/512")
    signs = []
    units = ((1, 0), (0, 1), (-1, 0), (0, -1))
    for p in product(range(4), repeat=6):
        # Clear the positive first pivot of 64(8G)-265I: 247 B - 4096 J.
        m = [[(247**2 - 4096, 0) if i == j else (0, 0) for j in range(4)] for i in range(4)]
        for (i, j), k in zip(combinations(range(4), 2), p):
            re, im = units[k]
            r, t = 247*64*re - 4096, 247*64*im
            m[i][j], m[j][i] = (r, t), (r, -t)
        while m:
            d, imaginary = m[0][0]
            require(imaginary == 0, "Non-Hermitian Schur complement")
            if d <= 0:
                signs.append(p)
                break
            following = []
            for j in range(1, len(m)):
                a, b = m[j][0]
                row = []
                for k in range(1, len(m)):
                    c, e = m[0][k]
                    u, v = m[j][k]
                    row.append((d*u - a*c + b*e, d*v - a*e - b*c))
                following.append(row)
            m = following
    require(signs == grams, "The independent Schur and principal-minor determinations differ")
    # Ordered lattice choices use no unit, conjugation or permutation quotient.
    # gamma=beta/(2+2i), n=8|gamma|^2; equality is 4P+X^2+Y^2=2304.
    require(all(n % 8 == 0 for n in scores), "Gaussian norm does not permit the common division")
    reduced = {n // 8 for n in scores}
    zs = [(x, y, x*x+y*y) for x in range(-8, 9) for y in range(-8, 9) if x*x+y*y in reduced]
    require(max(reduced) < 81 and len(zs) == points, "The Gaussian point list is incomplete")
    tally = Counter({(0, 0, 0): 1})
    for size in range(1, 6):
        following = Counter()
        for (P, X, Y), multiplicity in tally.items():
            for x, y, n in zs:
                if P+n+(5-size)*53 >= 256:
                    following[P+n, X+x, Y+y] += multiplicity
        tally = following
    ordered_hits = sum(v for (P, X, Y), v in tally.items() if 4*P + X*X + Y*Y == 2304)
    require(ordered_hits == 0 and tally[265, 10, 35] == 1, "Independent Gaussian lattice fit/control")
    scores_all = read_json(work / "overlap-anchors.json")["results"]["3"]["histogram_with_common_denominator"]
    cutoff = min(int(n) for n in scores_all if int(n) > 424)
    require(cutoff == 464, "Next realizable fidelity")
    return {**rebuilt, "independent_integer_schur_checks": 4096,
            "unquotiented_ordered_choices_after_norm_bound": sum(tally.values()),
            "unquotiented_fits": ordered_hits, "next_numerator_over_4096": cutoff}


def mask_vectors(records):
    values = np.array(records, dtype=np.uint64)
    bits = np.arange(64, dtype=np.uint64)
    support, low, high = [((values[:, j, None] >> bits) & 1).astype(np.int64) for j in range(3)]
    phases = ROOTS[low + 2*high]
    return phases[:, :, 0]*support, phases[:, :, 1]*support


def dense_second_stream(work):
    path = work / "second-candidates.tsv"
    firsts = rows(work / "anchor-orbits.tsv")
    anchors = [[int(row[k], 16) for k in ("support_hex", "low_phase_hex", "high_phase_hex")] for row in firsts]
    fr, fi = mask_vectors([(0, 0, 0), *anchors])
    require(all(int(r["id"]) == i for i, r in enumerate(firsts, 1)), "Ordered first IDs")
    ns = np.sum(fr*fr + fi*fi, axis=1)
    tr, ti = TARGET.T
    sr, si = fr @ tr + fi @ ti, fr @ ti - fi @ tr
    # Build the whole residual in coordinates before contracting with each b.
    residual_r = ns[:, None]*tr - sr[:, None]*fr + si[:, None]*fi
    residual_i = ns[:, None]*ti - si[:, None]*fr - sr[:, None]*fi
    totals = Counter()
    previous_generation = -1
    generation_firsts = set()
    batch = []

    def check(records):
        if not records:
            return
        ids, scores, kinds, masks = zip(*records)
        ids = np.array(ids, dtype=np.intp)
        br, bi = mask_vectors(masks)
        nb = np.sum(br*br + bi*bi, axis=1)
        yr, yi = br@tr + bi@ti, br@ti - bi@tr
        gr = np.sum(br*fr[ids] + bi*fi[ids], axis=1)
        gi = np.sum(br*fi[ids] - bi*fr[ids], axis=1)
        rr = np.sum(br*residual_r[ids] + bi*residual_i[ids], axis=1)
        ri = np.sum(br*residual_i[ids] - bi*residual_r[ids], axis=1)
        require(np.all(64*(yr*yr+yi*yi) == np.array(scores)*nb), "Dense second fidelity")
        require(np.all(np.where(kinds, 64*(gr*gr+gi*gi) == ns[ids]*nb, gr*gr+gi*gi == 0)),
                "Dense first/second Pauli overlap")
        require(np.all(64*(rr*rr+ri*ri) >= 9*nb*ns[ids]*(64*ns[ids]-sr[ids]**2-si[ids]**2)),
                "Dense integer residual threshold")

    def inverse_gray(x):
        y = 0
        while x:
            y ^= x
            x >>= 1
        return y

    with path.open() as stream:
        next(stream)
        for line in stream:
            fid, x, sid, lin, q, y, kind, s, lo, hi = line.split()
            fid, x, y = int(fid), int(x), int(y)
            require(x == int(firsts[fid-1]["fidelity_over_4096"]) and 287 <= y <= x, "Anchor ordering")
            require(kind in ("unbiased", "orthogonal"), "Unknown second overlap class")
            generation = (int(sid) << 28) | (int(lin) << 22) | inverse_gray(int(q))
            if generation != previous_generation:
                require(generation > previous_generation, "Repeated/nonmonotone raw ray")
                previous_generation = generation
                generation_firsts.clear()
            require(fid not in generation_firsts, "Duplicate ordered second")
            generation_firsts.add(fid)
            batch.append((fid, y, kind == "unbiased", (int(s, 16), int(lo, 16), int(hi, 16))))
            totals[fid, kind, 10*y < 4096] += 1
            if len(batch) == 2048:
                check(batch)
                batch.clear()
    check(batch)
    return totals


def prefixes(work):
    # Squaring twice is reversible because both sides are positive for every
    # actual first score. This tests that a uniform second-score cutoff of
    # 287 includes all witnesses of the analytical residual lower bound.
    for first in rows(work / "anchor-orbits.tsv"):
        x = int(first["fidelity_over_4096"])
        if x <= 424:
            continue
        margin = 9*4096 - 8*x - 64*286
        require(9*(4096-x) > x and margin > 0 and margin**2 > 36*x*(4096-x),
                "Second-score cutoff is too high")
    run([PYTHON, OVERLAPS / "verify_seconds.py", "--checker", work / "seconds", "--orbits",
         work / "anchor-orbits.tsv", "--old-counts", work / "second-anchor-counts.tsv",
         "--counts-output", work / "full-second-anchor-counts.tsv", "--audit-output", work / "second-controls.json"])
    steps = read_json(work / "second-controls.json")
    known = read_json(OUT / "full-second-anchor-check.json")
    for field in ("independent_stream_checks", "sum_over_representatives", "sum_over_all_physical_firsts"):
        require(steps[field] == known[field], f"Second-anchor controls or physical counts changed at {field}")
    run([work / "seconds", work / "supports.txt", work / "anchor-orbits.tsv", "--list", "all"],
        work / "second-candidates.tsv")
    compared = {k: compare_file(work, k) for k in ("full-second-anchor-counts.tsv",)}
    require(sha(work / "second-candidates.tsv") == FULL_SECOND_HASH, "Second stream content hash")
    dense_totals = dense_second_stream(work)
    for r in rows(work / "full-second-anchor-counts.tsv"):
        for kind in ("unbiased", "orthogonal"):
            for low, stem in ((True, "below_one_tenth"), (False, "old")):
                require(dense_totals[int(r["first_orbit"]), kind, low] == int(r[f"{stem}_{kind}"]),
                        "Dense second stream count differs")
    run([work / "pairs", work / "anchor-orbits.tsv", work / "second-candidates.tsv", work / "pair-orbit-counts.tsv"],
        work / "pair-orbits.tsv")
    compared.update({k: compare_file(work, k) for k in ("pair-orbits.tsv", "pair-orbit-counts.tsv")})
    measures = rows(work / "pair-orbit-counts.tsv")
    compatible = sum(int(r["remaining_physical_seconds"]) for r in measures)
    require(compatible == 273779 and len(rows(work / "pair-orbits.tsv")) == 13187, "Pair representative count")
    return {"ordered_seconds_checked_in_all_64_coordinates": sum(dense_totals.values()),
            "all_seconds_content_sha256": FULL_SECOND_HASH, "compatible_ordered_seconds": compatible,
            "no_shared_nonidentity_signed_pauli_for_retained_pairs": True,
            "ordered_pair_representatives": 13187, "byte_identical_files": compared}


def gaussian_times(v, c):
    return np.stack((v[:, 0]*c[:, 0] - v[:, 1]*c[:, 1],
                     v[:, 0]*c[:, 1] + v[:, 1]*c[:, 0]), axis=1)


def validate_logical_target(physical, decoded, generators):
    # Sum the four signed subgroup matrices on the unnormalized physical target
    # and replay the Clifford as explicit operations on pairs of Gaussian ints.
    v = TARGET.copy()
    for p in physical.subgroup(*generators):
        term = gaussian_times(TARGET, ROOTS[physical.PHASE[p]])
        v += term[LABELS ^ (p >> 7)]
    for name, *bits in decoded["circuit_in_order"]:
        bit = 1 << bits[0]
        if name == "H":
            flipped = v[LABELS ^ bit]
            v = np.where(((LABELS & bit) == 0)[:, None], v + flipped, flipped - v)
        elif name == "Sdg":
            sel = (LABELS & bit) != 0
            v[sel] = np.stack((v[sel, 1], -v[sel, 0]), axis=1)
        else:
            other = 1 << bits[1]
            if name == "CX":
                permutation = LABELS ^ np.where(LABELS & bit, other, 0)
            elif name == "SWAP":
                swap = ((LABELS & bit) != 0) != ((LABELS & other) != 0)
                permutation = LABELS ^ np.where(swap, bit | other, 0)
            else:
                raise ValueError(name)
            v = v[permutation]
    sel = (LABELS & 3) == decoded["fixed_two_low_bits_value"]
    require(np.all(v[~sel] == 0), "Decoded projection has leakage")
    primitive = np.array(decoded["primitive_amplitudes"], dtype=np.int64)
    divisor = np.broadcast_to(decoded["common_gaussian_divisor"], primitive.shape)
    require(np.array_equal(v[sel], 4*gaussian_times(primitive, divisor)), "Decoded 16 Gaussian entries")
    max_norm = int(np.max(np.sum(primitive**2, axis=1)))
    require(0 < max_norm < 256, "Hadamard bound for finite-field rank lifting")
    return primitive, max_norm


def stable_rank_output(text):
    return [line for line in text.splitlines() if not line.startswith("seconds ")]


def minimum_double_triples(work):
    run([work / "all_double_triples"], work / "all_anchors.txt")
    compare_file(work, "all_anchors.txt")
    candidates = (work / "all_anchors.txt").read_text().splitlines()
    keys = {tuple(sorted(map(int, row.split()[1:]))) for row in candidates if row.startswith("triple ")}
    saved = read_json(OUT / "double_triples_full.json")
    seen = set()
    target = sympy.Matrix([sympy.I**(int(x // 4 == 3) + int(x % 4 == 3)) for x in range(16)])
    for triple in saved["decompositions"]:
        codes, columns, weights = [], [], []
        for term in triple["terms"]:
            code = term["ray_code_base8_integer"]
            phases = [(code >> (3*i)) & 7 for i in reversed(range(16))]
            require(phases == [4 if p is None else p for p in term["phase_exponents"]], "Two-copy phase encoding")
            columns.append(sympy.Matrix([0 if p == 4 else sympy.I**p for p in phases]))
            r, i, d = term["coefficient_gaussian_rational"]
            weights.append((r + sympy.I*i)/d)
            codes.append(code)
        matrix = sympy.Matrix.hstack(*columns)
        recovered = matrix.gauss_jordan_solve(target)[0]
        require(all(sympy.expand(a-b) == 0 for a, b in zip(recovered, weights)), "Two-copy exact coefficients")
        seen.add(tuple(sorted(codes)))
    require(keys == seen and len(keys) == 16 and "all_pairs 674160840" in candidates, "Two-copy triple census")
    return {"enumerated_4q_stabilizer_rays": 36720, "triples": len(keys), "independent_three_term_coefficients": 48,
            "all_anchor_output_sha256": sha(work / "all_anchors.txt"), "calibrated_input_sha256": sha(OUT / "double_triples_full.json")}


def rank_tests(work):
    physical = load("prefix_physical", PAULIS / "physical_audit.py")
    decoder = load("prefix_decoder", PAULIS / "decode.py")
    # Rerun the two known positive/negative controls as well as the 8,100
    # cross-copy signed branches used in the pairwise-Pauli premise.
    run([PYTHON, CODE / "pauli_branches" / "verify.py", "--checker", work / "find_three", "--output",
         work / "branch-checks.json"])
    branches = read_json(work / "branch-checks.json")
    reference = read_json(OUT / "pauli-branch-four.json")
    for key in ("summary", "local_routes", "physical_multicopy_branches_by_test"):
        require(branches[key] == reference[key], "Single-Pauli comparison " + key)
    for a, b in zip(branches["calibrations"], reference["calibrations"], strict=True):
        for field in ("label", "amplitudes", "verdict", "witness"):
            require(a[field] == b[field], "Four-qubit dictionary calibration " + field)
    for a, b in zip(branches["multicopy_targets"], reference["multicopy_targets"], strict=True):
        require(a["amplitudes"] == b["amplitudes"] and a["verdict"] == b["verdict"] == "rank >=4",
                "Cross-copy rank certificate")
    for src, ref in (("local_pauli_visibility.py", "local-pauli-visibility.json"),
                     ("local_pauli_visibility_identities.py", "local-pauli-visibility-identities.json")):
        stdout, _ = run([PYTHON, CODE / src])
        require(json.loads(stdout) == read_json(OUT / ref), "Local X continuation sign/visibility check")
    seed_file = "pair-projection-seeds.json"
    witness_file = "pair-projection-receipts.tsv"
    entries = read_json(OUT / seed_file)
    keys = {r["key"] for r in rows(OUT / witness_file)}
    good = {k for k, row in entries.items() if row["verdict"] == "rank >=4"}
    require(keys == good and len(good) == 9, "Receipt labels and nine certified seed labels")
    result = {}
    for key in sorted(keys, key=int):
        s = entries[key]
        decoded = decoder.decode_branch(tuple(s["first"]), tuple(s["second"]))
        require(json.loads(json.dumps(decoded)) == s["decode"], "Full decoder output changed for " + key)
        generators = [physical.pauli(*p) for p in (s["first"], s["second"])]
        v, max_norm = validate_logical_target(physical, decoded, generators)
        target = work / ("double-pauli-" + key + ".txt")
        target.write_text("".join(f"{r} {i}\n" for r, i in v))
        message, _ = run([work / "find_three", target])
        lines = stable_rank_output(message)
        require(lines == stable_rank_output(s["stdout"]) and lines[0] == "rank >=4"
                and "all_pairs 674160840" in lines and "actual_triples 0" in lines, "Seed rank " + key)
        result[key] = {"signed_generators": [s["first"], s["second"]], "max_modulus_squared": max_norm,
                       "primitive_logical_target_sha256": sha(target), "rank_check": lines}
        print("recomputed rank >=4 for seed", key, flush=True)
    for filename in (seed_file, witness_file):
        shutil.copyfile(OUT / filename, work / filename)
    run([PYTHON, PAULIS / "physical_audit.py", "--out-dir", work,
         "--orbits", work / "signed-subgroups.npz", "--summary", work / "physical.json"])
    receipts = read_json(work / "physical.json")
    require(receipts["missing_or_unverified_pair_ids"] == [5735] and not receipts["receipt_failures"]
            and receipts["verified_actual_eliminations_and_signed_conjugacies"] == 13186,
            "Incorrect scope of the double-Pauli receipts")
    old = read_json(OUT / "pair-physical-audit.json")
    for field in ("inputs_sha256", "distinct_physical_signed_subgroups_per_seed",
                  "direct_six_qubit_matrix_replays", "missing_or_unverified_pair_ids"):
        require(old[field] == receipts[field], "Physical replay archive mismatch " + field)
    return {"reconstructed_two_copy_minimum_decompositions": minimum_double_triples(work),
            "signed_single_pauli_summary": branches["summary"],
            "calibrated_ranks": [r["verdict"] for r in branches["calibrations"]],
            "nine_double_pauli_targets": result, "physical_receipts": receipts}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--work", type=Path, help="Scratch directory for generated artifacts")
    mode.add_argument("--stage", type=Path, help="Copy the complete self-contained replay input tree here")
    ap.add_argument("--summary", type=Path, help="Optional persistent JSON summary; default is inside --work")
    ap.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("Python assertions must be enabled. Run without -O.")
    manifest = [*CXX_FILES.values(), *(CODE / p for p in PYTHON_DEPS)]
    if args.stage is not None:
        base = args.stage.resolve()
        for p in [*manifest, *(OUT / f for f in EVIDENCE), *(CODE.parent / f for f in PROOF_NOTES)]:
            to = base / p.relative_to(CODE.parent)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, to)
            require(sha(p) == sha(to), "Cannot stage " + str(p))
        print("self-contained replay tree written to", base, flush=True)
        return
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    dest = args.summary.resolve() if args.summary else work / "prefix-replay.json"
    os.environ["TMPDIR"] = str(work)
    tempfile.tempdir = str(work)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    compiler = shlex.split(args.cxx)
    start = time.monotonic()
    timings = {}
    for name, path in CXX_FILES.items():
        run([*compiler, "-std=c++17", "-O3", str(path), "-o", str(work / name)])
    timings["compile"] = round(time.monotonic()-start, 3)
    result = {
        "claim_scope": "Reconstruct all tagged first/second representatives and certify double-Pauli exclusion for exactly the 13,186 receipts. Pair 5735 is deliberately outside this certificate.",
        "python": platform.python_version(), "numpy": np.__version__, "sympy": sympy.__version__,
        "compiler": run([*compiler, "--version"])[0].splitlines()[0],
        "target_one_copy_gaussian_entries": [[1, 0], [1, 0], [1, 0], [0, 1]],
        "source_sha256_by_problem_relative_path": {str(p.relative_to(CODE.parent)): sha(p) for p in manifest},
        "evidence_sha256_by_problem_relative_path": {"out/" + name: sha(OUT / name) for name in EVIDENCE},
        "official_six_term_calibration_sha256": UPPER_HASH,
    }
    for name, step in (("census", census), ("low_gram", low_gram), ("prefixes", prefixes), ("ranks", rank_tests)):
        now = time.monotonic()
        print("starting", name, flush=True)
        result[name] = step(work)
        timings[name] = round(time.monotonic()-now, 3)
        print("completed", name, timings[name], "seconds", flush=True)
    result["seconds_by_stage"] = timings
    result["seconds_total"] = round(time.monotonic()-start, 3)
    for group in ("source_sha256_by_problem_relative_path", "evidence_sha256_by_problem_relative_path"):
        require(all(sha(CODE.parent / p) == h for p, h in result[group].items()), "Replay input changed")
    result["analytic_dependencies"] = [
        "The stabilizer affine-support/quadratic-phase normal form is exhaustive.",
        "The two-copy minimal triple classification and ancilla inheritance, the local Z and local X visibility arguments, and the cross-copy contractions imply that two decomposition terms cannot share a signed Pauli.",
        "The Gram and orthogonal-residual inequalities give the 1/10 initial and 287/4096 second thresholds. The common Gaussian phase and one-surviving-Gram argument give 464/4096 for a maximal first.",
        "Signed stabilizer projections and Clifford decoding cannot increase stabilizer rank. The finite-field exclusions lift by the Gaussian integer Hadamard bound.",
    ]
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print("verified 13,186 receipts; uncovered pair 5735; written", dest, flush=True)


if __name__ == "__main__":
    main()
