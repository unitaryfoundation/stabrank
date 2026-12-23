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

from collections import defaultdict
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


def _check_target_matches_challenge():
    """Confirm X^{ot 9}|CCZ>^{ot 3} matches the integer cube vector at all 512 entries."""
    target = target_vector("CCZ", 3)
    assert len(target) == 512
    scale = sp.Integer(16) * sp.sqrt(2)
    for i in range(512):
        expected = (-1) ** sum(((i >> s) & 7) == 0 for s in (0, 3, 6))
        actual = sp.simplify(scale * target[i ^ 511])
        assert actual == expected, f"CCZ^3 amplitude mismatch at i={i}: {actual} != {expected}"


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


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    t_start = time.monotonic()
    jobs = max(1, os.cpu_count() or 1)

    _check_target_matches_challenge()
    print(f"[0/5] Challenge target X^{{ot 9}}|CCZ>^{{ot 3}} verified (jobs={jobs}).", flush=True)

    cxx = _pick_cxx()
    with tempfile.TemporaryDirectory(prefix="ccz3_cert_") as tmp_str:
        tmp = Path(tmp_str)
        bins = {}
        for name in ("stage_cut", "stage_joint", "stage_real", "stage_ext"):
            out = tmp / name
            _compile(cxx, SRC_DIR / f"{name}.cpp", out, SRC_DIR)
            bins[name] = out

        # Stage 1: Local classifications & cut bound (Section 8 + Appendix F)
        t0 = time.monotonic()
        n_rays, n_aligned, span_shapes = ccz_cut.check_local_rays_and_spans()
        local_out = _capture([bins["stage_cut"], "local_blocks", jobs], cwd=tmp)
        ccz_cut.check_local_projections_and_aux(local_out)
        pairs_out = _capture([bins["stage_cut"], "pairs", jobs], cwd=tmp)
        raw_path = tmp / "raw.out"
        raw_path.write_text(pairs_out)
        n_lifts, n_ent = ccz_cut.classify_four_term_lifts(raw_path)
        cats_out = _capture([bins["stage_cut"], "cats"], cwd=tmp).strip()
        assert cats_out == "Four-term identities 39453 distinct scaled terms 27556", cats_out
        n_prod_orbits, n_joint_tests = ccz_cut.run_cut_exclusions()
        print(
            f"[1/5] Cut bound verified in {time.monotonic() - t0:.1f}s "
            f"({n_rays} rays, {n_aligned} aligned, spans={span_shapes}, 44 CCC/CCO/COO excluded, "
            f"{n_lifts} lifts -> {n_ent} entangled / 39453 total 4-term identities, "
            f"{n_prod_orbits} product-cut orbits + {n_joint_tests} joint line tests -> 0 survivors).",
            flush=True,
        )

        # Stage 2: Field, 30 classes, symmetries, dependent flips, boundary lemma (Sections 6, 7, 10)
        t0 = time.monotonic()
        ccz_classes.run_field_checks()
        classes = ccz_classes.generate_classes()
        assert len(classes) == 30
        n_joint_orbits, n_indep_outcomes = ccz_classes.run_cover_counts_patterns()
        n_flats = ccz_classes.run_dependent_and_boundary()
        for _, u, v, _ in classes:
            ccz_classes.write_sym_bin(u, v, tmp / f"sym_{u}_{v}.bin")
        print(
            f"[2/5] Structural & symmetry checks verified in {time.monotonic() - t0:.1f}s "
            f"({n_joint_orbits} joint orbits, 30 independent classes = {n_indep_outcomes} outcomes, "
            f"{n_flats} affine flats of F_2^6).",
            flush=True,
        )

        # Stage 3: Joint 7-qubit rank >= 5 lower bounds & initial 26-class exclusion (Section 9.1)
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
        seen_cases = set()
        excluded_24 = 0
        cand_5_28 = 0
        for line in proof_out.splitlines():
            if line.startswith("case "):
                cid = int(line.split()[1])
                seen_cases.add(cid)
                if line.endswith(" cover excluded"):
                    assert cid not in (5, 28)
                    excluded_24 += 1
            elif line == "Sparse span excluded.":
                excluded_24 += 1
            elif line == "Candidate spans require direct verification.":
                cand_5_28 += 1
        assert seen_cases == set(proof_ids)
        assert excluded_24 == 24 and cand_5_28 == 2

        ccz_orbits.prepare_class28_input(tmp / "all28.out", tmp / "test28.in")
        ccz_orbits.prepare_class5_input(tmp / "all5.out", tmp / "test5.in")
        check5_out = _capture(
            [bins["stage_ext"], "check5"], cwd=tmp, stdin_text=(tmp / "test5.in").read_text()
        ).splitlines()
        assert len(check5_out) == 4
        for d, line in enumerate(check5_out):
            parts = line.split()
            assert int(parts[0]) == d
            matches = int(parts[-1])
            if d < 3:
                assert matches == 0
            else:
                assert matches == 902
        for br in (0, 1, 3):
            ext_out = _capture(
                [bins["stage_ext"], "extension28", br], cwd=tmp, stdin_text=(tmp / "test28.in").read_text()
            ).splitlines()
            mask15 = [ln for ln in ext_out if ln.startswith("mask 15 ")]
            assert len(mask15) == 1
            m15_parts = mask15[0].split()
            if br < 2:
                assert int(m15_parts[-1]) == 0 and int(m15_parts[4]) == 6371348
            else:
                assert int(m15_parts[-1]) == 1283
        print(
            f"[3/5] 26-class projection & classes 5/28 obstructions verified in {time.monotonic() - t0:.1f}s "
            f"(7 rank>=5 lower bounds, 24 excluded directly, classes 5 & 28 excluded on opposite branches).",
            flush=True,
        )

        # Stage 4: Real-class odd exclusion, 6-qubit branch exhaustion, lifts & residuals (Section 9.2)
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
        expected_tests = {1: 216, 6: 411, 12: 518, 20: 924}
        tot_empty = tot_frames = tot_unknown = 0
        for line, cid in zip(stage_out, stage_order):
            parts = line.split()
            assert int(parts[1]) == cid and int(parts[4]) == expected_tests[cid]
            e, f_cnt, u_cnt = int(parts[6]), int(parts[8]), int(parts[10])
            assert e + f_cnt + u_cnt == expected_tests[cid]
            tot_empty += e
            tot_frames += f_cnt
            tot_unknown += u_cnt
        assert (tot_empty, tot_frames, tot_unknown) == (784, 776, 509)

        expected_orbit_counts = {1: (28, 307, 24), 6: (83, 1456, 63), 20: (3, 20, 3)}
        for cid in stage_order:
            _, u, v, _ = classes[cid]
            lifts_out = _capture(
                [bins["stage_real"], "lifts", cid, u, v, 1000000, 3, 1], cwd=tmp
            )
            lifts_path = tmp / f"lifts{cid}.out"
            lifts_path.write_text(lifts_out)
            rem_out = _capture([bins["stage_joint"], "residual", cid, u, v], cwd=tmp)
            assert rem_out.strip().rstrip(".").endswith("excluded"), rem_out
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

        # Stage 5: Branch obstructions for classes 1, 6, 20 & independent 276-case cross-check (Section 9.3)
        t0 = time.monotonic()
        assert ccz_final.make_branch_input(classes, 1, tmp / "orbits1.txt", tmp / "branch1.in") == 24
        b1_text = (tmp / "branch1.in").read_text()
        dense1 = _capture([bins["stage_ext"], "densebranch"], cwd=tmp, stdin_text=b1_text).splitlines()
        assert [int(row.split()[3]) for row in dense1] == [1, 2, 3, 0]
        assert all(
            row.startswith("orbit 14 ") and " free 0 " in row and row.endswith(" hits 0")
            for row in dense1[:3]
        )
        assert dense1[-1].endswith(" hits 1")

        sparse1 = _capture([bins["stage_ext"], "sparsebranch"], cwd=tmp, stdin_text=b1_text).splitlines()
        passed = defaultdict(list)
        for row in sparse1:
            s = row.split()
            assert int(s[3]) == len(passed[int(s[1])]) + 1 and int(s[5]) > 25
            passed[int(s[1])].append(int(s[-1]))
        assert set(passed) == set(range(24)) - {14}
        assert all(len(r) == 3 and r.count(0) >= 2 for j, r in passed.items() if j != 10)
        assert passed[10] == [1, 1, 0]

        detail10 = _capture([bins["stage_ext"], "sparsebranch", 10], cwd=tmp, stdin_text=b1_text)
        assert [int(r.split()[-1]) for r in detail10.splitlines() if r.startswith("orbit ")] == [1, 1, 0]
        ccz_final.verify_simultaneous_orbit10(classes, tmp / "orbits1.txt", detail10)

        assert ccz_final.make_branch_input(classes, 20, tmp / "orbits20.txt", tmp / "branch20.in") == 3
        dense20 = _capture(
            [bins["stage_ext"], "densebranch"], cwd=tmp, stdin_text=(tmp / "branch20.in").read_text()
        ).splitlines()
        results20 = {}
        for row in dense20:
            w = row.split()
            key = (int(w[1]), int(w[3]))
            assert key not in results20
            results20[key] = (int(w[5]), int(w[-1]))
        assert len(results20) == 12
        for i in range(3):
            assert results20[i, 0][1] > 0
            for b in (1, 3):
                assert results20[i, b] == (0, 0)

        ccz_final.check_compatible_classes(classes)
        for cid, n_expected in ((6, 83), (20, 4)):
            sieve_in = tmp / f"sieve{cid}.in"
            n_feasible = ccz_final.generate_sieve_input(classes, cid, tmp / f"orbits{cid}.txt", sieve_in)
            assert n_feasible == n_expected
            sieve_out = _capture([bins["stage_ext"], "sieve"], cwd=tmp, stdin_text=sieve_in.read_text())
            rows = sieve_out.splitlines()
            assert len(rows) == n_expected
            assert all(r.startswith("test ") and not r.endswith(" stopped") for r in rows)
            assert all(r.endswith(" hits 0") or r.endswith(" hits 0 joint 0") for r in rows)

        n_profiles, n_triple_obs, n_ext_cases = ccz_final.run_crosscheck(classes, tmp)
        assert (n_profiles, n_triple_obs, n_ext_cases) == (230, 15, 276)
        print(
            f"[5/5] Branch obstructions & 276-case cross-check verified in {time.monotonic() - t0:.1f}s "
            f"(class 1: 24 orbits, class 6: 83 sieve tests, class 20: 4 sieve + dense control, "
            f"crosscheck: {n_profiles} patterns / {n_triple_obs} triples / {n_ext_cases} extensions excluded).",
            flush=True,
        )

    elapsed = time.monotonic() - t_start
    print(f"All stages completed in {elapsed:.1f}s.", flush=True)
    print("CERTIFIED chi(CCZ^3) >= 8", flush=True)


if __name__ == "__main__":
    main()
