"""Exact search for rotation-fixed stabilizer rays of the locally rephased CS tensor.

A bit pair represents a+b*omega in F4. Multiplying all coordinates by omega
maps (a,b) to (b,a+b). Scalar normalization is immaterial for complex span.
Usage: .venv/bin/python research/problems/cs3-five/code/ternary_rotation.py
"""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from time import perf_counter


def rotate(x, m):
    pairs = sum(1 << (2*j) for j in range(m))
    a, b = x & pairs, (x >> 1) & pairs
    return b | ((a ^ b) << 1)


def binary_span(generators):
    out = [0]
    for v in generators:
        out += [v ^ x for x in out]
    return out


def supports(m):
    """Enumerate F4-linear subspaces, retaining a binary basis in F4 pairs."""
    spaces = {frozenset([0]): ()}
    for k in range(m):
        for space, basis in list(spaces.items()):
            if len(space) != 4**k:
                continue
            for v in range(1, 4**m):
                if v in space:
                    continue
                new_basis = basis + (v, rotate(v, m))
                spaces.setdefault(frozenset(binary_span(new_basis)), new_basis)
    return spaces


def kernel2(equations, n):
    echelon = {}
    for row in equations:
        while row:
            p = (row & -row).bit_length() - 1
            if p not in echelon:
                echelon[p] = row
                break
            row ^= echelon[p]
    generators = []
    for j in range(n):
        if j not in echelon:
            v = 1 << j
            for p in sorted(echelon, reverse=True):
                if (v & echelon[p]).bit_count() % 2:
                    v ^= 1 << p
            generators.append(v)
    return generators


def rotation_fixed(m):
    reps = [x for x in range(4**m) if x <= rotate(x,m) and x <= rotate(rotate(x,m),m)]
    columns, descriptions = [], []
    for space,basis in supports(m).items():
        n = len(basis)
        coordinates = {x: j for j,x in enumerate(binary_span(basis))}
        terms = [1 << j for j in range(n)] + [(1<<i) | (1<<j) for i,j in combinations(range(n),2)]
        flags = [sum(1<<j for j,t in enumerate(terms) if x & t == t) for x in range(1<<n)]
        constraints = [flags[t] ^ flags[rotate(t,n//2)] for t in range(1<<n)]
        generator = kernel2(constraints,len(terms))
        assert len(generator) == (n//2)**2
        for q in binary_span(generator):
            columns.append(tuple((-1)**((q & flags[coordinates[x]]).bit_count() % 2)
                                 if x in space else 0 for x in reps))
            descriptions.append((basis,q))
    assert len(set(columns)) == len(columns)
    weights = [sum(bool(x & (3 << (2*j))) for j in range(m)) for x in reps]
    r = tuple((1,0,-1,0)[w%4] for w in weights)
    s = tuple((0,-1,0,1)[w%4] for w in weights)
    return columns, descriptions, r, s


class TernarySpace:
    """Two bit planes encode the +1 and -1 components of a vector over F3."""
    def __init__(self, n):
        self.n = n
        self.mask = (1 << n) - 1

    def pack(self, v):
        plus = sum(1 << i for i,x in enumerate(v) if x % 3 == 1)
        minus = sum(1 << i for i,x in enumerate(v) if x % 3 == 2)
        return plus | (minus << self.n)

    def negate(self,x):
        return ((x & self.mask) << self.n) | (x >> self.n)

    def projective(self,x):
        return min(x,self.negate(x))

    def add(self,x,y):
        ap, am = x & self.mask, x >> self.n
        bp, bm = y & self.mask, y >> self.n
        az, bz = self.mask ^ (ap | am), self.mask ^ (bp | bm)
        plus = (ap & bz) | (bp & az) | (am & bm)
        minus = (am & bz) | (bm & az) | (ap & bp)
        return plus | (minus << self.n)

    def line(self,p,q):
        return (p,q,self.projective(self.add(p,q)),self.projective(self.add(p,self.negate(q))))


def projected_groups(cols,r,s):
    n = len(r)
    assert (r[0],s[0],r[1],s[1]) == (1,0,0,-1)
    vec = TernarySpace(n-2)
    groups = defaultdict(list)
    for j,col in enumerate(cols):
        proj = [x-col[0]*y+col[1]*z for x,y,z in zip(col[2:],r[2:],s[2:])]
        groups[vec.projective(vec.pack(proj))].append(j)
    return vec, dict(groups)


def exact_rank(columns):
    """Fraction-free Gaussian elimination over Q. Column scalings do not change rank."""
    basis = []
    for col in columns:
        v = list(col)
        for p,u in basis:
            if v[p]:
                a,b = v[p],u[p]
                v = [b*x-a*y for x,y in zip(v,u)]
        p = next((i for i,x in enumerate(v) if x), None)
        if p is not None:
            basis.append((p,v))
    return len(basis)


def fits(cols,r,s,indices):
    chosen = [cols[i] for i in indices]
    return exact_rank(chosen) == exact_rank(chosen+[r,s])


def five_candidates(cols,r,s):
    """Find every five-subset surviving the necessary rank test in characteristic 3."""
    vec, groups = projected_groups(cols,r,s)
    # If the quotient has a zero column, the cap argument requires separate handling.
    # This is proved computationally absent for the stated three-copy dictionary.
    assert 0 not in groups
    points = sorted(groups)
    print("quotient point multiplicities",sorted(Counter(map(len,groups.values())).items()),flush=True)
    heavy = set()
    for i,p in enumerate(points):
        for q in points[i+1:]:
            line = vec.line(p,q)
            if sum(len(groups.get(t,())) for t in line) >= 3:
                heavy.add(tuple(sorted(line)))
    print("lines with at least 3 labelled columns",len(heavy),flush=True)
    candidates = set()
    dense_planes = set()
    for line in sorted(heavy):
        on_line = tuple(sorted(j for p in line for j in groups.get(p,())))
        candidates.update(combinations(on_line,5))
        p,q = line[:2]
        # Every point outside this line belongs to a unique plane through it.
        buckets = defaultdict(list)
        offsets = tuple(v for t in line for v in (t,vec.negate(t)))
        for t in points:
            if t in line:
                continue
            # The nine remaining projective points of this plane, modulo the line.
            coset = min([t]+[vec.projective(vec.add(t,u)) for u in offsets])
            buckets[coset].extend(groups[t])
        for extras in buckets.values():
            labels = tuple(sorted(on_line+tuple(extras)))
            if len(labels) >= 5:
                dense_planes.add(labels)
    for labels in dense_planes:
        candidates.update(combinations(labels,5))
    print("planes with at least 5 labelled columns", len(dense_planes),
          "size distribution",sorted(Counter(map(len,dense_planes)).items()),flush=True)
    return candidates


if __name__ == "__main__":
    start = perf_counter()
    c2,_,r2,s2 = rotation_fixed(2)
    assert len(c2)==27
    pairs2 = sum(fits(c2,r2,s2,idx) for idx in combinations(range(len(c2)),2))
    triples2 = [idx for idx in combinations(range(len(c2)),3) if fits(c2,r2,s2,idx)]
    print("two-copy columns",len(c2),"two-term hits",pairs2,"three-term hits",len(triples2),flush=True)
    assert not pairs2 and triples2
    cols, desc, r, s = rotation_fixed(3)
    assert len(cols)==891
    print("three-copy rays by binary support dimension",sorted(Counter(len(b) for b,q in desc).items()),
          "orbit rows",len(r),"total five-subsets",comb(len(cols),5),flush=True)
    candidates = five_candidates(cols,r,s)
    print("mod-3 surviving five-subsets",len(candidates),flush=True)
    hits = [idx for idx in sorted(candidates) if fits(cols,r,s,idx)]
    print("rational exact hits",len(hits),flush=True)
    for idx in hits[:20]:
        print("solution",idx,[desc[i] for i in idx])
    print("elapsed seconds",round(perf_counter()-start,3))
