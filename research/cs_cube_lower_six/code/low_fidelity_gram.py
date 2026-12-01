"""Exact Gram and target-overlap tests for maximum fidelity at most 424/4096."""
from collections import Counter
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "out"


def determinant_terms(k):
    # Determinant of 64 H - 265 I. Store the real part since the matrix is Hermitian.
    terms = []
    for perm in permutations(range(k)):
        sign = sum(perm[i] > perm[j] for i,j in combinations(range(k),2)) & 1
        edges = [(i,j) for i,j in enumerate(perm) if i!=j]
        entry = (-1)**sign * 247**(k-len(edges)) * 64**len(edges)
        # Edges touching vertex 0 have phase zero.
        terms.append((entry,[(i,j) for i,j in edges if i and j]))
    return terms


def gram_test():
    all_terms = [determinant_terms(k) for k in range(1,6)]
    edges = list(combinations(range(1,5),2))
    retained = []
    for exponents in product(range(4),repeat=6):
        p = dict(zip(edges,exponents))
        p.update({(j,i):-e for (i,j),e in list(p.items())})
        for terms in all_terms:
            det = sum(c*(1,0,-1,0)[sum(p[edge] for edge in path)%4] for c,path in terms)
            if det <= 0:
                retained.append(exponents)
                break
    assert retained == [(2,)*6]
    return retained


def target_test():
    rows = json.loads((OUT/"overlap-anchors.json").read_text())["runs"]["m3_direct"]["complete_stdout"]
    scores = {int(row.split()[2]) for row in rows.splitlines() if row.startswith("bin ")}
    low = 2048-4*424
    zs = [(x,y,x*x+y*y) for x in range(-21,22) for y in range(-21,22)
          if low<=x*x+y*y<=424 and x*x+y*y in scores]
    tested=hits=0
    for u in zs:
        if not (u[0]>=u[1]>=0):
            continue
        pool = [v for v in zs if v[2]<=u[2]]
        for tail in combinations_with_replacement(pool,4):
            v=(u,)+tail
            norm=sum(z[2] for z in v)
            if norm<2048:
                continue
            tested+=1
            x=sum(z[0] for z in v)
            y=sum(z[1] for z in v)
            if 8*norm+2*(x*x+y*y)==9*4096:
                hits+=1
    return sorted({v[2] for v in zs}),len(zs),tested,hits


if __name__ == "__main__":
    retain=gram_test()
    scores, gaussians, tested, hits=target_test()
    print(json.dumps(dict(gram_choices=4**6, surviving_gram_phases=retain, scores=scores,
                          gaussian_values=gaussians, tuples_tested=tested, exact_fits=hits),indent=2))
