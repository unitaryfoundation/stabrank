"""Support-only obstruction for one rotation orbit of three terms and two fixed rays.

Outside A union rot(A) union rot^2(A), two real fixed columns must span both
the real and imaginary components of the rephased CS target. This check does
not assume any internal phase for the three terms.
"""
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations
from math import gcd
from time import perf_counter
from ternary_rotation import binary_span, rotate, rotation_fixed


def span_mask(points):
    return sum(1 << x for x in points)


def points_of(mask):
    while mask:
        p = mask & -mask
        yield p.bit_length()-1
        mask ^= p


def affine_supports(m):
    n = 2*m
    subspaces = {1: ()}
    for k in range(n):
        for mask,basis in list(subspaces.items()):
            if len(basis) != k:
                continue
            # Only extend by a coset representative, not by every point in each coset.
            old = tuple(points_of(mask))
            rest = set(range(1 << n)).difference(old)
            while rest:
                v = min(rest)
                coset = [v ^ z for z in old]
                rest.difference_update(coset)
                subspaces.setdefault(mask | span_mask(coset), basis+(v,))
    for mask,basis in subspaces.items():
        old = tuple(points_of(mask))
        rest = set(range(1 << n))
        while rest:
            a = min(rest)
            coset = [a ^ z for z in old]
            rest.difference_update(coset)
            yield span_mask(coset), (a,basis)


def generators(m):
    """Independent coordinate scalings, copy swaps, simultaneous conjugation over F4."""
    domain = range(4**m)
    for j in range(m):
        mask = 3 << (2*j)
        yield [x ^ (x & mask) ^ (rotate(x,m) & mask) for x in domain]
    for j in range(m-1):
        yield [x ^ ((((x>>(2*j))^(x>>(2*j+2))) & 3) * 5 << (2*j)) for x in domain]
    yield [x ^ ((x & sum(2 << (2*j) for j in range(m)))>>1) for x in domain]


def support_orbits(m):
    supports = dict(affine_supports(m))
    pending = set(supports)
    gens = list(generators(m))
    while pending:
        first = min(pending)
        queue, seen = [first], {first}
        while queue:
            mask = queue.pop()
            pts = tuple(points_of(mask))
            for p in gens:
                image = span_mask(p[j] for j in pts)
                if image not in seen:
                    seen.add(image)
                    queue.append(image)
        pending.difference_update(seen)
        yield first,supports[first],len(seen)


def canonical(v):
    pivot = next((x for x in v if x),0)
    if not pivot:
        return ()
    d = reduce(gcd,v)
    sign = 1 if pivot > 0 else -1
    return tuple(sign*y//d for y in v)


def fixed_pairs(cols,r,s,rows):
    """Enumerate fixed pairs passing the outside-support test over Q."""
    er = next((i for i in rows if r[i]),None)
    ei = next((i for i in rows if s[i]),None)
    if er is None and ei is None:
        return combinations(range(len(cols)),2)
    if er is not None and ei is not None:
        eligible = []
        for j,c in enumerate(cols):
            a,b = c[er]*r[er],c[ei]*s[ei]
            if (a or b) and all(c[t]==a*r[t]+b*s[t] for t in rows):
                eligible.append((j,a,b))
        return [(j,k) for (j,a,b),(k,d,e) in combinations(eligible,2) if a*e!=b*d]
    target = r if er is not None else s
    first = er if er is not None else ei
    projected = defaultdict(list)
    for j,c in enumerate(cols):
        residual = tuple(c[t]-c[first]*target[first]*target[t] for t in rows)
        projected[canonical(residual)].append(j)
    zero = projected.pop((),[])
    # A projected-zero column may vanish identically outside the union.
    pure = [j for j in zero if cols[j][first]]
    pairs = {tuple(sorted((j,k))) for j in pure for k in range(len(cols)) if k!=j}
    for indices in projected.values():
        for j,k in combinations(indices,2):
            x,y=cols[j],cols[k]
            if any(x[first]*y[t] != y[first]*x[t] for t in rows):
                pairs.add((j,k))
    return pairs


def census(m=3, max_k=6):
    cols,_,r,s = rotation_fixed(m)
    reps = [x for x in range(4**m) if x<=rotate(x,m) and x<=rotate(rotate(x,m),m)]
    totals=Counter()
    survivors=[]
    for mask,(a,basis),size in support_orbits(m):
        k = len(basis)
        if k>max_k:
            continue
        outside = tuple(i for i,x in enumerate(reps)
                        if all(not (mask>>z & 1) for z in (x,rotate(x,m),rotate(rotate(x,m),m))))
        count = (len(cols)*(len(cols)-1)//2 if not outside else len(fixed_pairs(cols,r,s,outside)))
        totals[k,"all_orbits"]+=1
        totals[k,"all_supports"]+=size
        if count:
            totals[k,"passing_orbits"]+=1
            totals[k,"passing_supports"]+=size
            survivors.append((k,size,len(outside),count,mask,a,basis,outside))
    for k in range(max_k+1):
        print(k,{name:totals[k,name] for name in ('all_orbits','all_supports','passing_orbits','passing_supports')})
    return survivors


if __name__=='__main__':
    start=perf_counter()
    survivors=census()
    for k,size,nrows,pairs,mask,a,basis,rows in survivors:
        print("retained support",k,size,nrows,pairs,hex(mask),a,basis)
    print("elapsed seconds",round(perf_counter()-start,3))
