"""Independent four-qubit affine-phase census plus exact endpoint and sign controls."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import json
import math

import anchor_census as ac


def affine_four():
    hist = Counter()
    for dim in range(5):
        for pivs in combinations(range(4),dim):
            rows = []
            for p in pivs:
                options = [1 << p]
                for j in range(p+1,4):
                    if j not in pivs:
                        options += [x ^ (1 << j) for x in options]
                rows.append(options)
            for basis in product(*rows):
                xs = [0]
                for row in basis:
                    xs += [x ^ row for x in xs]
                pairs = list(combinations(range(dim),2))
                free = sum(1 << v for v in range(4) if v not in pivs)
                for origin in range(16):
                    if origin & ~free:
                        continue
                    phase = [int((x ^ origin) & 3 == 3) + int((x ^ origin) >> 2 == 3) for x in xs]
                    for linear in product(range(4), repeat=dim):
                        line = [sum(a*((y >> bit)&1) for bit,a in enumerate(linear)) for y in range(1<<dim)]
                        for edges in range(1 << len(pairs)):
                            bins = [0,0,0,0]
                            for y in range(1<<dim):
                                cross = sum(((edges >> h)&1) * ((y >> i)&1) * ((y >> j)&1)
                                            for h,(i,j) in enumerate(pairs))
                                bins[(phase[y] - line[y] - 2*cross) % 4] += 1
                            norm = (bins[0]-bins[2])**2 + (bins[1]-bins[3])**2
                            hist[(16*norm)//(1<<dim)] += 1
    assert sum(hist.values()) == 36720 and max(hist) == 100 and min(hist) == 0
    return hist


def strict_above(score, first):
    """True when the analytic lower bound exceeds score/65536, squared exactly."""
    x, y = Fraction(first,65536), Fraction(score,65536)
    a = Fraction(85,768)*(1-x)
    z = x/256
    return a > y+z and (a-y-z)**2 > 4*y*z


def main():
    src = json.loads((ac.OUT / "anchor-census.json").read_text())
    h = affine_four()
    assert h == {int(x):v for x,v in src["by_k"]["0"]["histogram"].items()}
    totals = [sum(data["histogram"].values()) for data in src["by_k"].values()]
    clifford = [4**k * math.prod(2*(4**j-1)*2**(2*j-2) for j in range(1,k+1)) for k in range(5)]
    # |Sp(2k,2)| = 2^(k^2) times product_j(4^j-1). Clifford rays add Pauli translations.
    assert clifford == [4**k * 2**(k*k)*math.prod(4**j-1 for j in range(1,k+1)) for k in range(5)]
    sectors = [t*t*c for t,c in zip(totals,clifford)]
    assert sum(sectors) == 2**8 * math.prod(1+2**j for j in range(1,9))
    first = json.loads((ac.OUT / "anchor-first-orbits.json").read_text())["orbits"]
    thresholds = {}
    for f in sorted({r["fidelity_score_65536"] for r in first},reverse=True):
        q = next(i for i in range(5000,6000) if not strict_above(i,f))
        assert strict_above(q-1,f) and not strict_above(q,f)
        thresholds[f] = q
    assert min(thresholds.values()) == ac.MIN_SCORE
    m = ac.side_pauli_maps()
    ex = ac.expectations(4)
    assert all(all(ex[p] == ex[m[j][p]] for p in range(512)) for j in range(len(m)))
    assert sum(ac.signed_expectation8()[p] for p in ac.generated(8,[1<<(8+j) for j in range(8)])) == 10000
    flipped = [(1 << (8+j)) ^ (1 << 16 if j == 0 else 0) for j in range(8)]
    flipped_score = sum(ac.signed_expectation8()[p] for p in ac.generated(8,flipped))
    assert flipped_score == 2000 and flipped_score < ac.MIN_SCORE
    controls = dict(four_qubit_affine_dictionary=sum(h.values()), four_qubit_histogram=dict(sorted(h.items())),
                    signed_side_code_counts=totals, full_dictionary_by_Schmidt_k=sectors,
                    full_eight_qubit_count=sum(sectors), second_threshold_by_first=thresholds,
                    all_plus_score=10000, wrong_sign_score=flipped_score,
                    target_preserving_side_maps=len(m))
    (ac.OUT/"anchor-controls.json").write_text(json.dumps(controls,indent=2)+"\n")
    print(json.dumps(controls,ensure_ascii=False))


if __name__ == "__main__":
    main()
