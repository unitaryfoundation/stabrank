"""Recompute the five-term exclusion for the six-qubit controlled-S cube."""
import argparse
import csv
from fractions import Fraction
from itertools import permutations, product
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time


CODE = Path(__file__).resolve().parent
OUT = CODE.parent / "out"
PY = sys.executable


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def check_table_transport():
    groups = json.loads((OUT / "double_triples_full.json").read_text())["decompositions"]
    local = (1, 1, 1, 1j)
    t = [a*b for a in local for b in local]
    rays, weighted = set(), set()
    roots = (1, 1j, -1, -1j)
    def key(line):
        return tuple((int(v.real), int(v.imag)) for v in line)
    for entry in groups:
        terms = []
        for term in entry["terms"]:
            a, b, d = term["coefficient_gaussian_rational"]
            vec = [0 if e is None else roots[e] for e in term["phase_exponents"]]
            n = sum(bool(x) for x in vec)
            require(n in (1,16), "Unexpected two-copy support")
            sq = Fraction(a*a+b*b,d*d)
            require(sq == (4 if n==1 else Fraction(1,2)), "Incorrect coefficient norm")
            require(d in (1,2), "Expected integral coordinates after scaling by two")
            if n == 16:
                rays.add(tuple(vec))
            terms.append(key([v*(a+1j*b)*(2//d) for v in vec]))
        weighted.add(tuple(sorted(terms)))
    require(len(rays)==32 and len(weighted)==16, "Two-copy optimal rays")
    for v in rays:
        for x,z in product(range(16),repeat=2):
            shifted = [v[i^x]*(-1)**((i&z).bit_count()) for i in range(16)]
            normal = tuple(h*shifted[0].conjugate() for h in shifted)
            require(normal==v or normal not in rays, "A Pauli identifies distinct optimal full rays")
    source = next(iter(weighted))
    transported = set()
    for p,q in product(permutations(range(4)),repeat=2):
        perm = [4*p[j//4]+q[j%4] for j in range(16)]
        triple = []
        for line in source:
            image = [0]*16
            for j,dest in enumerate(perm):
                image[dest] = complex(*line[j])*t[dest]*t[j].conjugate()
            triple.append(key(image))
        transported.add(tuple(sorted(triple)))
    require(transported==weighted, "The weighted local target symmetries fail to cover the deck")
    print("Two-copy optimal triples: all 16 weighted transports and 32 full-ray Pauli orbits checked.",flush=True)


def certify(work):
    start=time.monotonic()
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    os.environ.pop("PYTHONOPTIMIZE",None)
    check_table_transport()
    prefix=work/"prefix"
    subprocess.run([PY,CODE/"prefix_replay.py","--work",prefix],check=True)
    report=json.loads((prefix/"prefix-replay.json").read_text())
    require(report["prefixes"]["ordered_pair_representatives"]==13187, "Ordered pairs incomplete")
    receipt=report["ranks"]["physical_receipts"]
    require(receipt["missing_or_unverified_pair_ids"]==[5735] and not receipt["receipt_failures"],"Double Pauli coverage")
    with (prefix/"pair-orbits.tsv").open() as f:
        last=list(csv.DictReader(f,delimiter="\t"))[5735]
    with (prefix/"anchor-orbits.tsv").open() as f:
        first=next(r for r in csv.DictReader(f,delimiter="\t") if r["id"]==last["first_orbit"])
    q=sum((sum(((x>>(2*j))&3)==3 for j in range(3))%2)<<x for x in range(64))
    def ray(row,cols):
        return tuple(int(row[col],16) for col in cols)
    require(ray(first,("support_hex","low_phase_hex","high_phase_hex"))==((1<<64)-1,0,0),"First physical anchor")
    require(ray(last,("support_hex","low_hex","high_hex"))==((1<<64)-1,0,q),"Second physical anchor")
    checker=work/"rank3_slice"
    compiler=shlex.split(os.environ.get("CXX","c++"))
    subprocess.run([*compiler,"-O3","-std=c++17",CODE/"rank3_slice.cpp","-o",checker],check=True)
    subprocess.run([PY,CODE/"last_pair_three.py","--two",OUT/"last-pair-two.json",
                    "--verify",OUT/"last-pair-three.json","--checker",checker],check=True)
    subprocess.run([PY,CODE/"last_pair_four.py","--three",OUT/"last-pair-three.json",
                    "--verify",OUT/"last-pair-four.json","--checker",prefix/"find_three"],check=True)
    require(len(json.loads((OUT/"last-pair-four.json").read_text()))==5,"Four-qubit coverage")
    print(f"Full local replay {time.monotonic()-start:.2f} s",flush=True)
    print("CERTIFIED chi(CS^3) >= 6",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,help="Keep recomputed data under this directory.")
    args=parser.parse_args()
    require(__debug__ and not os.environ.get("PYTHONOPTIMIZE"),"Use ordinary Python with assertions enabled")
    if args.work:
        args.work.mkdir(parents=True,exist_ok=True)
        certify(args.work.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="stabrank-cs3-") as tmp:
            certify(Path(tmp))
