"""Record coefficient partitions for the two exhaustive sources of T5 bases."""
from collections import Counter
from itertools import combinations
import ctypes as ct
import sys
import numpy as np
import t7_branch as branch
import t7_lower as lower
from t7_lower import require


def five():
    v = lower.rays()
    ids = {lower.phase_code(row): i for i, row in enumerate(v)}
    for indices in lower.five_sets(v):
        rows = v[list(indices)]
        a, p = lower.reduce_rows(rows)
        if len(p) != 5:
            continue
        w, q = lower.reduce_rows([lower.E, lower.O, *rows])
        require(len(q) == 6, "unexpected augmented rank")
        base = tuple(lower.phase_code(row) for row in rows)
        for _, code, _ in lower.completions(w, a, p):
            yield ('sixV' if code in ids else 'fiveV'), base+(code,)


def lifts(path):
    lib = ct.CDLL(path)
    plant = branch.controls(lib)
    for key in branch.STAGES:
        b = branch.Branch(key)
        reps, covered = branch.census(b, lib)
        if key == (4,0):
            require(plant in covered, "missing planted control")
        n = 0
        for base in reps:
            hits, *_ = branch.lift(b, lib, base)
            n += len(hits)
            for codes in hits:
                yield ''.join(map(str,key)), codes
        require(n == branch.EXPECTED[key][3], "unexpected lift count")
        print('lift count',key,n,flush=True)


def profile(codes):
    rows = np.array([[lower.UNITS[e] if e>=0 else 0 for e in code] for code in codes])
    c = branch.coefficients(rows, branch.TARGET)
    dirs = [tuple(map(int, row)) for row in branch.project_rows(c.T)[0]]
    require((0,0) not in dirs, "zero coefficient direction")
    groups = list(map(lower.stabilizers, codes))
    edges = [(i,j) for i,j in combinations(range(6),2)
             if not lower.compatible(groups[i],groups[j])]
    shape = ''.join(map(str,sorted(Counter(dirs).values())))
    return shape, dirs, edges


def run(path,lib=None):
    counts = Counter()
    source = lifts(lib) if lib else five()
    with open(path,'x') as out:
        for tag, codes in source:
            if not lib:
                rows = np.array([[lower.UNITS[e] if e>=0 else 0 for e in code] for code in codes])
                require(branch.verified(rows)==tuple(sorted(codes)), "five-ray reconstruction failed")
            shape, dirs, edges = profile(codes)
            counts[tag if not lib else 'bad',len(edges),shape] += 1
            print(tag,*( ''.join('.' if e<0 else str(e) for e in code) for code in codes),file=out)
    require(sum(counts.values())==(27782 if lib else 2428), "unexpected total record count")
    for k,n in sorted(counts.items()):
        print(*k,n)


if __name__=='__main__':
    run(*sys.argv[1:])
