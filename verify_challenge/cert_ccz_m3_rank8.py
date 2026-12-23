"""Exact certificate for chi(|CCZ>^{ot 3}) >= 8.

Prints:
    CERTIFIED chi(CCZ^3) >= 8

Rebuilds the entire exact exclusion of seven-term stabilizer decompositions of
|CCZ>^{ot 3} from scratch in a temporary working directory using integer,
Gaussian-integer, and prime-field arithmetic with no floating-point margins and
no stored search outputs. Uses chi(|CCZ>) >= 2 (bounds/CCZ-m1-lower-2.json) and
chi(|CCZ>^{ot 2}) >= 4 (bounds/CCZ-m2-lower-4.json). See
research/ccz_m3_rank8/proof.md for the self-contained proof and stage map.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "research" / "ccz_m3_rank8"
sys.path.insert(0, str(ROOT / "verify_challenge"))
sys.path.insert(0, str(SRC_DIR))

from stabrank_verify import target_vector  # noqa: E402
import ccz_classes  # noqa: E402
import ccz_cut  # noqa: E402
import ccz_final  # noqa: E402
import ccz_orbits  # noqa: E402


# Expected per-class results of the 26-class seven-qubit projection search:
# cid -> (orbits, allowed, rays, max_support, target_support, outcome)
EXPECTED_26_CLASSES = {
    0: (196, 2299, 150, 128, 92, "span_excluded"),
    2: (1302, 2007, 128, 1, 104, "cover_excluded"),
    3: (1092, 2026, 280, 4, 88, "cover_excluded"),
    4: (734, 1742, 128, 1, 88, "cover_excluded"),
    5: (1280, 9192, 1187, 128, 80, "candidate"),
    7: (1253, 1757, 128, 1, 104, "cover_excluded"),
    8: (2378, 1939, 260, 4, 88, "cover_excluded"),
    9: (1253, 1741, 128, 1, 104, "cover_excluded"),
    10: (3110, 2206, 160, 4, 96, "cover_excluded"),
    11: (1076, 4838, 162, 128, 84, "span_excluded"),
    13: (2898, 2245, 160, 4, 96, "cover_excluded"),
    14: (516, 8436, 387, 128, 80, "span_excluded"),
    15: (1802, 1855, 128, 1, 104, "cover_excluded"),
    16: (1778, 2028, 264, 4, 88, "cover_excluded"),
    17: (1040, 2074, 160, 4, 96, "cover_excluded"),
    18: (938, 2128, 160, 4, 96, "cover_excluded"),
    19: (1802, 3490, 136, 128, 84, "span_excluded"),
    21: (3398, 2351, 416, 4, 96, "cover_excluded"),
    22: (3398, 2348, 416, 4, 96, "cover_excluded"),
    23: (4382, 2315, 288, 4, 96, "cover_excluded"),
    24: (2390, 7952, 296, 128, 80, "span_excluded"),
    25: (348, 1937, 128, 1, 104, "cover_excluded"),
    26: (295, 1922, 280, 4, 88, "cover_excluded"),
    27: (2322, 2290, 160, 4, 96, "cover_excluded"),
    28: (802, 8274, 610, 128, 80, "candidate"),
    29: (968, 2428, 160, 4, 96, "cover_excluded"),
}


def _check_target_matches_challenge(stage_joint_bin: Path, cwd: Path):
    """Confirm C++ cube() and Python f_cube() both equal 16*sqrt(2)*X^{ot 9}|CCZ>^{ot 3}."""
    target = target_vector("CCZ", 3)
    assert len(target) == 512
    cpp_vals = list(map(int, _capture([stage_joint_bin, "dump_cube"], cwd=cwd).split()))
    assert len(cpp_vals) == 512
    scale = sp.Integer(16) * sp.sqrt(2)
    for i in range(512):
        py_val = ccz_orbits.f_cube(i)
        assert cpp_vals[i] == py_val, f"C++ cube() != Python f_cube() at i={i}"
        actual = sp.simplify(scale * target[i ^ 511])
        assert actual == cpp_vals[i], f"CCZ^3 amplitude mismatch at i={i}: {actual} != {cpp_vals[i]}"


def _pick_cxx() -> str:
    env = os.environ.get("CXX")
    if env:
        return env
    for cand in ("clang++", "g++"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("No C++20 compiler found (tried clang++, g++).")


def _compile(cxx: str, src: Path, out: Path, inc: Path):
    cmd = [cxx, "-std=c++20", "-O3", "-pthread", "-UNDEBUG", f"-I{inc}", str(src), "-o", str(out)]
    subprocess.run(cmd, check=True)


def _capture(cmd, cwd: Path, stdin_text: str | None = None) -> str:
    proc = subprocess.run(
        list(map(str, cmd)),
        cwd=cwd,
        input=stdin_text,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _parse_proof_batch(proof_out: str):
    """Parse stage_joint proof_batch output and return per-class records."""
    records = {}
    current_id = None
    for line in proof_out.splitlines():
        if line.startswith("case "):
            parts = line.split()
            cid = int(parts[1])
            orbits = int(parts[6])
            allowed = int(parts[8])
            rays = int(parts[10])
            idx_target = parts.index("target")
            size_tokens = parts[12:idx_target]
            max_supp = max(int(tok.split("x")[0]) for tok in size_tokens)
            target_supp = int(parts[idx_target + 1])
            if line.endswith(" cover excluded"):
                assert 5 * max_supp < target_supp
                records[cid] = (orbits, allowed, rays, max_supp, target_supp, "cover_excluded")
                current_id = None
            else:
                assert 5 * max_supp >= target_supp
                records[cid] = [orbits, allowed, rays, max_supp, target_supp, None]
                current_id = cid
        elif line == "Sparse span excluded.":
            assert current_id is not None
            records[current_id][5] = "span_excluded"
            records[current_id] = tuple(records[current_id])
            current_id = None
        elif line == "Candidate spans require direct verification.":
            assert current_id is not None
            records[current_id][5] = "candidate"
            records[current_id] = tuple(records[current_id])
            current_id = None
    assert current_id is None
    return records


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    t_start = time.monotonic()
    jobs = max(1, os.cpu_count() or 1)

    cxx = _pick_cxx()
    with tempfile.TemporaryDirectory(prefix="ccz3_cert_") as tmp_str:
        tmp = Path(tmp_str)
        bins = {}
        for name in ("stage_cut", "stage_joint", "stage_real"):
            out = tmp / name
            _compile(cxx, SRC_DIR / f"{name}.cpp", out, SRC_DIR)
            bins[name] = out

        # Stage 0: Verify C++ cube() and Python f_cube() against stabrank_verify.target_vector("CCZ", 3)
        _check_target_matches_challenge(bins["stage_joint"], cwd=tmp)
        print(f"[0/5] Challenge target X^{{ot 9}}|CCZ>^{{ot 3}} verified against C++ cube() (jobs={jobs}).", flush=True)

        # Stage 1: Local classifications & cut bound (Proposition 1)
        t0 = time.monotonic()
        n_rays, n_aligned, span_shapes = ccz_cut.check_local_rays_and_spans()
        local_out = _capture([bins["stage_cut"], "local_blocks", jobs], cwd=tmp)
        ccz_cut.check_local_projections_and_aux(local_out)
        pairs_out = _capture([bins["stage_cut"], "pairs", jobs], cwd=tmp)
        raw_path = tmp / "raw.out"
        raw_path.write_text(pairs_out)
        n_lifts, n_ent = ccz_cut.classify_four_term_lifts(raw_path)
        cats_out = _capture([bins["stage_cut"], "cats"], cwd=tmp).strip()
        cats_parts = cats_out.split()
        assert cats_parts[:6] == ["Four-term", "identities", "39453", "distinct", "scaled", "terms"]
        assert cats_parts[6] == "27556" and cats_parts[7:9] == ["product", "terms"]
        n_prod_terms = int(cats_parts[9])
        assert n_prod_terms == 900 and cats_parts[10:] == ["misaligned", "0"], cats_out
        n_prod_orbits, n_joint_tests = ccz_cut.run_cut_exclusions()
        print(
            f"[1/5] Cut bound verified in {time.monotonic() - t0:.1f}s "
            f"({n_rays} rays, {n_aligned} aligned, lem:UV 5-element exact, spans={span_shapes}, "
            f"44 CCC/CCO/COO rank>=6, 9 pairs jobs hit/lifts asserted, {n_lifts} lifts -> {n_ent} entangled / "
            f"39453 total 4-term identities ({n_prod_terms} product terms, 0 misaligned), "
            f"{n_prod_orbits} product-cut orbits + {n_joint_tests} joint line tests -> 0 survivors).",
            flush=True,
        )

        # Stage 2: 30 classes, 6,384 Clifford symmetry verification, dependent flips, boundary lemma
        t0 = time.monotonic()
        classes = ccz_classes.generate_classes()
        assert len(classes) == 30
        n_joint_orbits, n_indep_outcomes = ccz_classes.run_cover_counts_patterns()
        n_flats = ccz_classes.run_dependent_and_boundary()
        for _, u, v, _ in classes:
            ccz_classes.write_sym_bin(u, v, tmp / f"sym_{u}_{v}.bin")
        sym_in = "".join(f"{i} {u} {v}\n" for i, u, v, _ in classes)
        sym_out = _capture([bins["stage_joint"], "verify_sym"], cwd=tmp, stdin_text=sym_in).strip()
        assert sym_out == "Verified 6384 Clifford symmetry maps across 30 classes.", sym_out
        print(
            f"[2/5] Structural, symmetry & boundary checks verified in {time.monotonic() - t0:.1f}s "
            f"({n_joint_orbits} joint orbits, 30 independent classes = {n_indep_outcomes} outcomes, "
            f"6384 Clifford symmetries verified, {n_flats} affine flats of F_2^6).",
            flush=True,
        )

        # Stage 3: Joint 7-qubit rank >= 5 lower bounds & initial 26-class exclusion
        t0 = time.monotonic()
        seven_ids = (0, 1, 5, 6, 12, 20, 28)
        lower_in = "".join(f"{i} {classes[i][1]} {classes[i][2]}\n" for i in seven_ids)
        lower_out = _capture([bins["stage_joint"], "lower", jobs], cwd=tmp, stdin_text=lower_in)
        lower_lines = lower_out.splitlines()
        assert len(lower_lines) == 7
        expected_allowed = {0: 40, 1: 116, 5: 72, 6: 274, 12: 74, 20: 92, 28: 26}
        for line, cid in zip(lower_lines, seven_ids):
            parts = line.split()
            assert parts[0] == "class" and int(parts[1]) == cid
            assert int(parts[3]) == expected_allowed[cid]
            assert parts[4] == "groups" and int(parts[5]) == 0

        lower28_out = _capture([bins["stage_joint"], "lower28", jobs], cwd=tmp)
        assert len(lower28_out.splitlines()) == 2
        for cid, k in ((5, 72), (28, 26)):
            bits = (tmp / f"lower{cid}.bits").read_text().strip()
            assert len(bits) == 32768 and set(bits) <= {"0", "1"} and bits.count("1") == k

        real_four = {1, 6, 12, 20}
        proof_ids = [i for i in range(30) if i not in real_four]
        assert len(proof_ids) == 26
        proof_in = "".join(
            f"{i} {classes[i][1]} {classes[i][2]} {ccz_classes.class_profile(classes[i][1], classes[i][2])}\n"
            for i in proof_ids
        )
        proof_out = _capture([bins["stage_joint"], "proof_batch", jobs], cwd=tmp, stdin_text=proof_in)
        records = _parse_proof_batch(proof_out)
        assert records == EXPECTED_26_CLASSES, records
        n_cover = sum(v[5] == "cover_excluded" for v in records.values())
        n_span = sum(v[5] == "span_excluded" for v in records.values())
        n_cand = sum(v[5] == "candidate" for v in records.values())
        assert (n_cover, n_span, n_cand) == (19, 5, 2)

        ccz_orbits.verify_class5_and_28_exact_spans(tmp / "all5.out", tmp / "all28.out")
        print(
            f"[3/5] 26-class projection & exact 5/28 spans verified in {time.monotonic() - t0:.1f}s "
            f"(7 rank>=5 lower bounds; 19 cover-excluded + 5 span-excluded + 2 candidate orbits in classes 5 & 28).",
            flush=True,
        )

        # Stage 4: Real-class odd exclusion, 6-qubit branch exhaustion, lifts & residuals
        t0 = time.monotonic()
        odd_order = (20, 12, 6, 1)
        odd_in = "".join(f"{i} {classes[i][1]} {classes[i][2]}\n" for i in odd_order)
        odd_out = _capture([bins["stage_joint"], "odd_batch", jobs], cwd=tmp, stdin_text=odd_in).splitlines()
        assert len(odd_out) == 4
        expected_odd = {20: 800, 12: 402, 6: 311, 1: 136}
        for line, cid in zip(odd_out, odd_order):
            parts = line.split()
            assert int(parts[1]) == cid and int(parts[4]) == expected_odd[cid] and int(parts[6]) == 0

        stage_order = (1, 6, 12, 20)
        stage_in = "".join(f"{i} {classes[i][1]} {classes[i][2]}\n" for i in stage_order)
        stage_out = _capture(
            [bins["stage_real"], "stage_batch", jobs], cwd=tmp, stdin_text=stage_in
        ).splitlines()
        assert len(stage_out) == 4
        expected_stage = {
            1: (216, 69, 88, 59),
            6: (411, 62, 162, 187),
            12: (518, 237, 179, 102),
            20: (924, 416, 347, 161),
        }
        for line, cid in zip(stage_out, stage_order):
            parts = line.split()
            got = (int(parts[4]), int(parts[6]), int(parts[8]), int(parts[10]))
            assert int(parts[1]) == cid and got == expected_stage[cid], (cid, got)

        expected_orbit_counts = {1: (28, 307, 24), 6: (83, 1456, 63), 20: (3, 20, 3)}
        for cid in stage_order:
            _, u, v, _ = classes[cid]
            lifts_out = _capture(
                [bins["stage_real"], "lifts", cid, u, v, 1000000, 3, 1], cwd=tmp
            )
            lifts_path = tmp / f"lifts{cid}.out"
            lifts_path.write_text(lifts_out)
            rem_out = _capture([bins["stage_joint"], "residual", cid, u, v], cwd=tmp)
            if cid in (1, 6):
                assert rem_out.strip().endswith("Sparse span excluded."), rem_out
            else:
                assert rem_out.strip().endswith("cover excluded"), rem_out
            if cid == 12:
                assert not any(ln.startswith("solution ") for ln in lifts_out.splitlines())
            else:
                n_raw, n_seen, n_orbs = ccz_orbits.reduce_orbits(
                    classes, cid, lifts_path, tmp / f"orbits{cid}.txt"
                )
                assert (n_raw, n_seen, n_orbs) == expected_orbit_counts[cid]
        print(
            f"[4/5] Real classes {{1, 6, 12, 20}} verified in {time.monotonic() - t0:.1f}s "
            f"(1649 odd reps excluded; 2069 6-qubit tests = 784 empty + 776 frames + 509 undecided; "
            f"4 residuals excluded; lifts/orbits = 1:307/24, 6:1456/63, 12:0/0, 20:20/3).",
            flush=True,
        )

        # Stage 5: Non-circular phased extension exclusion across all 276 generator choices
        t0 = time.monotonic()
        n_choices, n_sums, n_profiles, n_triple = ccz_final.run_extension_proof(classes, tmp)
        assert (n_choices, n_sums, n_profiles, n_triple) == (276, 132667, 230, 15)
        print(
            f"[5/5] Phased extension exclusion verified in {time.monotonic() - t0:.1f}s "
            f"({n_choices} generator choices across 92 orbits of {{5, 20, 28}} -> {{6}} -> {{1}}, "
            f"{n_sums} phased sums tested, 0 extensions; {n_profiles} triple patterns / {n_triple} obstructed).",
            flush=True,
        )

    elapsed = time.monotonic() - t_start
    print(f"All stages completed in {elapsed:.1f}s.", flush=True)
    print("CERTIFIED chi(CCZ^3) >= 8", flush=True)


if __name__ == "__main__":
    main()
