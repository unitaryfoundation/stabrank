"""Affine dictionaries, overlap census and Gram inequalities."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb
from pathlib import Path
import json
import csv
import subprocess
import numpy as np
import sympy as sp

PH = (1, 1j, -1, -1j)
PHASE_VALUES = np.array([1, 1j, -1, -1j, 0], dtype=complex)
WITNESS = Path(__file__).resolve().parents[2] / "bounds/CS-m3-upper-6.json"


def rotate(x, m):
    pairs = sum(1 << (2*j) for j in range(m))
    a, b = x & pairs, (x >> 1) & pairs
    return b | ((a ^ b) << 1)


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


def support_input(m,orbit,output):
    if orbit:
        records=list(support_orbits(m))
    else:
        records=[(mask,coords,1) for mask,coords in sorted(affine_supports(m))]
    metadata=[]
    print(m,int(orbit),len(records),file=output)
    for mask,(a,basis),weight in records:
        k=len(basis)
        if orbit and k==2*m:
            chars=[]
            for w in range(m+1):
                physical=sum(1<<(2*j) for j in range(w))
                l=sum(((physical&b).bit_count()%2)<<j for j,b in enumerate(basis))
                chars.append((l,comb(m,w)*3**w))
        else:
            chars=[(l,1) for l in range(1<<k)]
        print(k,a,weight,len(chars),*basis,*(x for row in chars for x in row),file=output)
        metadata.append((mask,a,basis,weight))
    return metadata


def small_affine_supports(n):
    """Generate one explicit basis for each linear space and one point per coset."""
    npts=2**n
    for k in range(n+1):
        seen=set()
        for base in combinations(range(1,npts),k):
            span=[0]
            for b in base:
                span.extend([j^b for j in span])
            if len(set(span)) != 2**k:
                continue
            signature=tuple(sorted(span))
            if signature in seen:
                continue
            seen.add(signature)
            remaining=set(range(npts))
            while remaining:
                x0=min(remaining)
                support=[x0^j for j in span]
                remaining.difference_update(support)
                yield k,support


def phase_matrices(k):
    n=2**k
    grid=np.array([[(i>>j)&1 for j in range(k)] for i in range(n)],dtype=np.int32)
    lin=np.array(list(product(range(4),repeat=k)),dtype=np.int32)
    qq=list(combinations(range(k),2))
    quad=np.array(list(product(range(2),repeat=len(qq))),dtype=np.int32)
    if qq:
        quad_mono=np.array([grid[:,i]*grid[:,j] for i,j in qq])
    else:
        quad_mono=np.empty((0,n),dtype=np.int32)
    return (((lin@grid.T)[:,None,:]+2*(quad@quad_mono)[None,:,:]) % 4).reshape(-1,n).astype(np.uint8)


def stabilizers(n):
    npts=2**n
    phases=[phase_matrices(k) for k in range(n+1)]
    blocks=[]
    for k,idx in small_affine_supports(n):
        block=np.full((len(phases[k]),npts),4,dtype=np.uint8)
        block[:,idx]=phases[k]
        blocks.append(block)
    result=np.concatenate(blocks)
    assert len({row.tobytes() for row in result})==len(result)
    return result


def from_term(term):
    n = len(term["x0"])
    k = term["k"]
    result = np.zeros(2**n, dtype=np.complex128)
    def integer(bits):
        return sum(int(b) << (n-1-j) for j,b in enumerate(bits))
    shift = integer(term["x0"])
    rows = [integer(row) for row in term["W"]]
    for bits in product(range(2), repeat=k):
        x = shift
        for b, row in zip(bits, rows):
            if b:
                x ^= row
        phase = sum(b*l for b,l in zip(bits,term["l"]))
        phase += 2*sum(bits[s]*bits[t]*term["Q"][s][t]
                       for s in range(k) for t in range(s,k))
        result[x] = PH[phase % 4]
    return result


def sympy_int(a):
    return sp.Integer(int(a.real)) + sp.I*int(a.imag)


def exact_matrix(a):
    return sp.Matrix([[sympy_int(z) for z in row] for row in a])


def target(n):
    return np.array([PH[sum((x>>(2*j))&3 == 3 for j in range(n)) % 4]
                     for x in range(4**n)])


def census(executable, records, m, orbit, work, save_list):
    stem=f"m{m}_{'orbits' if orbit else 'direct'}"
    path=work/(stem+".input")
    with path.open("w") as f:
        meta=support_input(m,orbit,f)
    args=[str(executable),"census",str(path)]+([str(save_list)] if save_list else [])
    out=subprocess.run(args,check=True,capture_output=True,text=True).stdout
    counts={}
    settings={}
    for row in out.splitlines():
        key,*args=row.split()
        if key=="bin":
            k,f,n=map(int,args)
            counts[(k,f)]=n
        else:
            settings[key]=float(args[0]) if key=="seconds" else int(args[0])
    assert sum(counts.values())==settings["all"]
    settings["support_representatives"]=len(meta)
    settings["complete_stdout"]=out
    records[stem]=settings
    return counts,meta


def dense(m):
    rays=stabilizers(2*m)
    re=np.array([1,0,-1,0,0],dtype=np.int64)[rays]
    im=np.array([0,1,0,-1,0],dtype=np.int64)[rays]
    tt=target(m)
    tr,ti=tt.real.astype(np.int64),tt.imag.astype(np.int64)
    r=re@tr+im@ti
    i=re@ti-im@tr
    sizes=np.sum(rays!=4,axis=1)
    d=4**m
    numer=(r*r+i*i)*(d//sizes)
    combos=Counter((int(n).bit_length()-1,int(u)) for n,u in zip(sizes,numer))
    return combos,rays[numer==max(numer)]


def summary(tab,m):
    denom=16**m
    all_f=Counter()
    by_k={}
    passing=0
    for (k,f),n in sorted(tab.items()):
        all_f[f]+=n
        rec=by_k.setdefault(str(k),{"all":0,"passing":0,"histogram":{}})
        rec["all"]+=n
        rec["histogram"][str(f)]=n
        if 10*f>=denom:
            passing+=n
            rec["passing"]+=n
    hi=max(all_f)
    return {"denominator":denom,"ray_count":sum(all_f.values()),"at_least_one_tenth":passing,
            "maximum":str(Fraction(hi,denom)),"number_at_maximum":all_f[hi],
            "histogram_with_common_denominator":dict(sorted(all_f.items())),"by_support_dimension":by_k}


def identify(vec,meta_by_mask):
    support=[int(x) for x in np.flatnonzero(vec)]
    sid,a,basis=meta_by_mask[sum(1<<x for x in support)]
    x=[a]
    for b in basis:
        x.extend([z^b for z in x])
    v=vec[x]*vec[a].conjugate()
    exps=[next(e for e,h in enumerate((1,1j,-1,-1j)) if h==z) for z in v]
    k=len(basis)
    l=sum((exps[1<<j]%2)<<j for j in range(k))
    coeff=[exps[1<<j]//2 for j in range(k)]
    for j,h in combinations(range(k),2):
        gap=(exps[(1<<j)|(1<<h)]-exps[1<<j]-exps[1<<h])%4
        assert gap%2==0
        coeff.append(gap//2)
    q=sum(v<<j for j,v in enumerate(coeff))
    mono=[1<<i for i in range(k)]+[(1<<i)|(1<<j) for i,j in combinations(range(k),2)]
    for y,e in enumerate(exps):
        assert ((l&y).bit_count()+2*sum(b for b,c in zip(coeff,mono) if c&y==c))%4==e
    return sid,l,q


def source_witness(meta_by_mask):
    w=json.loads(WITNESS.read_text())["witness"]
    cols=[from_term(t) for t in w["terms"]]
    tgt=target(3)
    check=sp.zeros(64,1)
    out=[]
    for j,(v,t,c) in enumerate(zip(cols,w["terms"],w["coeffs"])):
        mask_size=int(np.count_nonzero(v))
        amp=v.conj()@tgt
        value=Fraction(int(amp.real)**2+int(amp.imag)**2,64*mask_size)
        rayid=identify(v,meta_by_mask)
        out.append({"official_one_based_index":j+1,"integer_overlap":[int(amp.real),int(amp.imag)],
                    "support_size":mask_size,"fidelity":str(value),"list_identifier":list(rayid),
                    "at_least_one_tenth":value>=Fraction(1,10)})
        check+=sp.sympify(c)*exact_matrix(v.reshape(-1,1))/sp.sqrt(2**t['k'])
    assert (check-exact_matrix(tgt.reshape(-1,1))/8).applyfunc(sp.expand)==sp.zeros(64,1)
    return out


def inverse_gray(q):
    q^=q>>1
    q^=q>>2
    q^=q>>4
    q^=q>>8
    return q^(q>>16)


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


def target_test(scores):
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


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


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

ROOTS = np.array([[1,0],[0,1],[-1,0],[0,-1]], dtype=np.int64)
LABELS = np.arange(64, dtype=np.int64)
T_PHASE = np.array([0,0,0,1], dtype=np.int64)
TARGET = ROOTS[sum(T_PHASE[(LABELS >> s) & 3] for s in (0,2,4))]


def independent_gram(grams, scores, points):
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
    require(sum(tally.values()) == 17883136, "Unquotiented lattice count")
