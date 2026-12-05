"""Exact three-copy CS lower bound. Recompute witness tables in a temporary directory."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "research/cs_cube_lower_six"
sys.path.insert(0, str(SRC))
import census
import exceptional
import joint
import matching
import single_pauli
from census import require

# Raw files use their published byte encoding. For structured results, hashes cover
# the canonical JSON (sorted keys, UTF-8, compact separators), excluding run times.
EXPECTED = {
    "all_anchors.txt": "11775699802704359c334d0a90c9e2c2fbdb3d35e3633e51b4c3b1a2bf45c459",
    "allowed-pairs": "c4791f7f1252922c76c08a1a7d4f09b8f46633169d832f36bec39b417da03202",
    "anchor-orbits.tsv": "91fb80a7c50a1f115165dd080cf6a0d878da86dc2d556762ac5966bb1499635e",
    "anchors.tsv": "55047a167da539220ddbee5df5b714d87671be5e0c101d66b743e9af6a138830",
    "certified-seeds": "460ec5a6e64e79bc5b1bc05fcc559f7124695722501fb7ea3f7bee3debfe6922",
    "covered-pair-ids": "dd2eb35d55ddac8d49fbc4868c2adae9d63b6cf7aeed1943e3dffb2835fd94fb",
    "final-targets": "d130f94100aa3690be1f92220c321e2a1c32bedfb514821c85efbe5d22301b66",
    "five-survivors": "db4160a36c24e203abbfe7050ec24adaeb895d7007f8b1ce92ac3c41694d1a87",
    "full-second-anchor-counts.tsv": "1b4f683f57e22d134b828fae02b5c2f1ae9bf1f92a0569cd8a3855d38ea2d7b4",
    "matching": "7cd42c8135ad3f97b1a4944b86a7c596f7b43a6e7edcb082b619d8068aaa0ace",
    "pair-orbit-counts.tsv": "c08b90d608e633dd568774f3e053263f3108d88d4580a367310943b900b943ac",
    "pair-orbits.tsv": "eee6467d87a23a858feec29a824afc924cdca8070fd038d996c8dab6bf3782dd",
    "pair-projection-receipts.tsv": "b9bee23a6d8fac4d249d0f56fb3f81556ffdaf5b74985023d5762cdffc676473",
    "score-histogram-2": "262b6889ba8a427ca9c8a616d848ff71a41d1085eec055c74148d90899a03705",
    "score-histogram-3": "d2ab2fef7432f446596c4a2ace3187f964165977c2282ea407d6e1194c493197",
    "second-anchor-counts.tsv": "47e04ddff6ab769d444626afcf41d1a343bd381b113d35ce68bbea329828677a",
    "second-candidates.tsv": "5c573b025636da3d84d25828186ae45ff6b4b2e7f247243e103b4a0961c9a0a0",
    "single-outcomes": "3e576648b2a6b75b9c7472f7010c676325662a29b2436fb054438b988872c94d",
    "supports.tsv": "f9b767fbe27fe88d1e1151f11e0d96465f3abff69f55058bf9db7294f2383b34",
    "upper-witness": "f5239442e55de91e35daab342768e05ec612f4269511af5a5af2a7ad6247affd",
    "upper-witness-overlaps": "d308829e51adf0a5b1f7557b119f46bf3e1a6520d3bde4586fe747f2d8d64508"
}


def checked(name, value):
    if isinstance(value, Path):
        with value.open("rb") as stream:
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        fingerprint = hashlib.sha256(raw).hexdigest()
    require(fingerprint == EXPECTED[name], f"{name}: unexpected SHA-256 {fingerprint}")


def capture_file(command, target):
    with target.open("w") as stream:
        subprocess.run(command, stdout=stream, check=True)


def first_and_second(work):
    import numpy as np
    executable = work/"anchors"
    printed = {}
    for m in (2, 3):
        listing = work/"anchors.tsv" if m==3 else None
        direct, meta = census.census(executable, printed, m, False, work, listing)
        orbit, _ = census.census(executable, printed, m, True, work, None)
        require(direct == orbit, "Affine and symmetry-reduced censuses differ")
        if m==2:
            require(direct==census.dense(2)[0], "Two-copy dense control")
        summary = census.summary(direct,m)
        # Normalize integer dictionary keys before sorting canonical JSON.
        checked(f"score-histogram-{m}", json.loads(json.dumps(summary)))
    require(summary["ray_count"]==315057600 and summary["at_least_one_tenth"]==418472, "Six-qubit census")
    checked("anchors.tsv", listing)
    used = set()
    top = set()
    tally = Counter()
    prev = (-1,-1,-1)
    for row in census.rows(listing):
        sid, linear, quad, score = [int(row[k]) for k in ("support_id","linear_parity","quadratic_mask","fidelity_numerator")]
        order = (sid, linear, census.inverse_gray(quad))
        require(order>prev and score*10>=4096, "Duplicate, unsorted or under-threshold ray")
        prev = order
        used.add(sid)
        tally[len(meta[sid][2]),score] += 1
        if score==1000:
            top.add((sid,linear,quad))
    require(tally=={k:v for k,v in direct.items() if 10*k[1]>=4096}, "Listed score bins")
    support_table = work/"supports.tsv"
    with support_table.open("w") as stream:
        stream.write("support_id\torigin\tbasis_in_coordinate_order\n")
        for sid in sorted(used):
            _,a,basis,_ = meta[sid]
            stream.write(f"{sid}\t{a}\t{','.join(map(str,basis))}\n")
    checked("supports.tsv", support_table)
    meta_by_mask = {mask:(j,a,b) for j,(mask,a,b,_) in enumerate(meta)}
    checked("upper-witness", census.WITNESS)
    checked("upper-witness-overlaps", census.source_witness(meta_by_mask))
    small, maxima = census.dense(1)
    require(census.summary(small,1)["maximum"]=="5/8" and len(maxima)==8, "Single-copy calibration")
    expected_top = {census.identify(np.kron(a,np.kron(b,c)),meta_by_mask)
                    for a,b,c in product(census.PHASE_VALUES[maxima],repeat=3)}
    require(top==expected_top and len(top)==512, "Maximal-fidelity product states")
    scores = {score for _,score in direct}
    grams = census.gram_test()
    require(grams==[(2,)*6], "Five-column Gram matrices")
    lattice = census.target_test(scores)
    require(lattice==([360,392,400,416,424],40,46302,0), "Gaussian lattice exclusion")
    census.independent_gram(grams, lattice[0], lattice[1])
    require(min(s for s in scores if s>424)==464, "Lowest possible first score")

    support_input = work/"m3_direct.input"
    first = work/"anchor-orbits.tsv"
    second = work/"second-anchor-counts.tsv"
    capture_file([executable,"first",support_input,listing,second], first)
    checked(first.name, first)
    checked(second.name, second)
    firsts = census.rows(first)
    selected = [r for r in firsts if int(r["fidelity_over_4096"])>424]
    require(len(firsts)==44 and len(selected)==32 and sum(int(r["orbit_size"]) for r in selected)==201896,
            "First-orbit coverage")
    for row in selected:
        x = int(row["fidelity_over_4096"])
        margin = 9*4096-8*x-64*286
        require(9*(4096-x)>x and margin>0 and margin**2>36*x*(4096-x), "Second-score cutoff")
    counts = work/"full-second-anchor-counts.tsv"
    all_seconds = work/"second-candidates.tsv"
    capture_file([executable,"second",support_input,first,"--counts"],counts)
    capture_file([executable,"second",support_input,first,"--list","all"],all_seconds)
    checked(counts.name,counts)
    checked(all_seconds.name,all_seconds)
    dense = census.dense_second_stream(work)
    for row in census.rows(counts):
        i=int(row["first_orbit"])
        for kind in ("unbiased","orthogonal"):
            for low,stem in ((True,"below_one_tenth"),(False,"old")):
                require(dense[i,kind,low]==int(row[f"{stem}_{kind}"]), "Second-ray dense check")
    pairs = work/"pair-orbits.tsv"
    pair_counts = work/"pair-orbit-counts.tsv"
    capture_file([executable,"pairs",first,all_seconds,pair_counts],pairs)
    checked(pairs.name,pairs)
    checked(pair_counts.name,pair_counts)
    require(len(census.rows(pairs))==13187 and sum(dense.values())==376001, "Ordered pairs")
    require(sum(int(r["remaining_physical_seconds"]) for r in census.rows(pair_counts))==273779,
            "Physical ordered pairs")
    print("315057600 six-qubit rays; 32 qualifying first orbits; 376001 -> 273779 -> 13187 pairs.",flush=True)


def exceptional_pair(work,witnesses):
    firsts = {r["id"]:r for r in census.rows(work/"anchor-orbits.tsv")}
    row = census.rows(work/"pair-orbits.tsv")[5735]
    first = firsts[row["first_orbit"]]
    graph = sum((sum(((x>>(2*j))&3)==3 for j in range(3))%2)<<x for x in range(64))
    require([int(first[k],16) for k in ("support_hex","low_phase_hex","high_phase_hex")]==[(1<<64)-1,0,0]
            and [int(row[k],16) for k in ("support_hex","low_hex","high_hex")]==[(1<<64)-1,0,graph],
            "Exceptional pair is not the constant/graph pair")
    normals = exceptional.hyperplanes()
    require(len(normals)==1500, "Two-qubit hyperplane count")
    allowed = exceptional.initial(normals,witnesses["two_qubit_cuts"])
    require(len(allowed)==356 and (0,0,1) in allowed, "Two-qubit coefficient set including zero")
    pairs = exceptional.make_pairs(allowed)
    checked("allowed-pairs",pairs)
    rank = work/"rank"
    exceptional.controls(rank)
    counts = []
    for cut in witnesses["three_qubit_cuts"]:
        pairs = exceptional.screen(rank,cut,pairs)
        counts.append(len(pairs))
    require(counts==[129,92,27,9,6,5], "Three-qubit sieve")
    checked("five-survivors",pairs)
    final = witnesses["four_qubit_cuts"]
    require(sorted(tuple(map(tuple,row["pair"])) for row in final)==sorted(pairs), "Coverage of the five survivors")
    targets=[]
    for row in final:
        data = exceptional.reduced(row["pair"],row["map"])
        require(exceptional.check(rank,data,work), "Four-qubit exclusion")
        targets.append(data)
    checked("final-targets",targets)
    print("Exceptional pair: 564 coefficient pairs -> 129 -> 92 -> 27 -> 9 -> 6 -> 5 -> 0.",flush=True)


def verify(work, matching_only=False):
    compiler = shlex.split(os.environ.get("CXX","c++"))
    helpers = ("two_copy",) if matching_only else ("anchors","rank","two_copy","receipts")
    for name in helpers:
        subprocess.run([*compiler,"-std=c++17","-O3",SRC/(name+".cpp"),"-o",work/name],check=True)
    listing = work/"all_anchors.txt"
    capture_file([work/"two_copy"], listing)
    checked(listing.name,listing)
    groups = matching.recover_deck(listing)
    result = matching.match(groups)
    checked("matching",result)
    require(result["compatible_shared_choices"]==18 and not result["hits"] and result["positive_control"],
            "Signed X matching or planted control")
    print("Weighted matching: 18 compatible positions, 0 hits; planted solution recovered.",flush=True)
    if matching_only:
        print(json.dumps(result,indent=2))
        return
    first_and_second(work)
    single_file = work/"single-pauli.json"
    witnesses = json.loads((SRC/"witnesses.json").read_bytes())
    # All three reductions use the already computed pair lists. Their targets
    # are independent and their output paths are disjoint. Wait for every rank
    # decision before checking coverage and printing the certificate claim.
    cores = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()
    with ThreadPoolExecutor(max_workers=min(3,cores or 1)) as workers:
        singles = workers.submit(single_pauli.verify,work/"rank",single_file)
        joint_ranks = workers.submit(joint.verify,work,work/"rank",work/"receipts",witnesses["reference_subgroups"])
        last_pair = workers.submit(exceptional_pair,work,witnesses)
        singles.result()
        seeds,verified = joint_ranks.result()
        last_pair.result()
    single = json.loads(single_file.read_bytes())
    checked("single-outcomes", [single[k] for k in ("summary","local_routes","physical_multicopy_branches_by_test")])
    checked("certified-seeds",seeds)
    checked("covered-pair-ids",verified)
    checked("pair-projection-receipts.tsv",work/"pair-projection-receipts.tsv")
    print("9 independent four-qubit target checks; 541728 signed subgroups; 13186 physical exclusions.",flush=True)
    print("CERTIFIED chi(CS^3) >= 6",flush=True)


if __name__=="__main__":
    require(__debug__ and not os.environ.get("PYTHONOPTIMIZE"), "Use Python with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,help="Keep regenerated intermediates in a new, empty directory.")
    parser.add_argument("--matching-only",action="store_true",help="Rebuild the two-copy triples and test the 18 weighted positions.")
    args=parser.parse_args()
    if args.work:
        args.work.mkdir(parents=True,exist_ok=True)
        require(not any(args.work.iterdir()), "Please supply an empty directory for this replay")
        verify(args.work.resolve(), args.matching_only)
    else:
        with tempfile.TemporaryDirectory(prefix="stabrank-cs3-") as dirname:
            verify(Path(dirname), args.matching_only)
