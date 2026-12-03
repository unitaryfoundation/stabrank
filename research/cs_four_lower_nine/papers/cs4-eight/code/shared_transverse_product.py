"""Product six-term sectors after a negative two-copy transverse measurement."""
from collections import Counter,defaultdict
from itertools import combinations,combinations_with_replacement
import json
import numpy as np
from shared_diagonal_product import connectivity
from six_upper_screen import OUT,ROOTS,projected_slice
from two_copy_cut import stabilizers,MOD,UNITS,INV,rank_mod


def quotient_key(rows):
    piv=np.argmax(rows!=0,axis=1)
    return (rows*INV[rows[np.arange(len(rows)),piv],None]%MOD).astype(np.uint32)


def classes(rows):
    ordered=defaultdict(list)
    for i,row in enumerate(rows):ordered[row.tobytes()].append(i)
    return list(ordered.values())


def pools(rows,w):
    first=np.flatnonzero(w)[0]
    quotient=(rows*w[first]-rows[:,first,None]*w)%MOD
    projected=quotient_key(quotient)
    if np.any(np.all(projected==0,axis=1)):raise ValueError("stabilizer target")
    pair_classes=classes(projected)
    pairs=[v for c in pair_classes for v in combinations(c,2)]
    flats=set()
    for cl in pair_classes:
        anchor=projected[cl[0]].astype(np.int64);h=np.flatnonzero(anchor)[0]
        vals=(quotient-quotient[:,h,None]*(int(INV[anchor[h]])*anchor%MOD))%MOD
        norm=quotient_key(vals)
        inside=tuple(np.flatnonzero(np.all(norm==0,axis=1)))
        if set(inside)!=set(cl):raise ValueError("line incidence")
        for group in classes(norm):
            if len(inside)+len(group)<4 or not np.any(norm[group[0]]):continue
            t=tuple(sorted(map(int,(*inside,*group))))
            if t not in flats and rank_mod(rows[list(t)])==3:flats.add(t)
    return pairs,sorted(flats)


def three_constraints(pool,rows,w):
    h=set()
    for j,k in combinations(range(len(pool)),2):
        a,b=rows[[pool[j],pool[k]]]
        if rank_mod([a,b,w])==2:continue
        mask=sum(1<<i for i,c in enumerate(pool) if rank_mod([a,b,rows[c]])==2)
        h.add(mask)
    counts=Counter();alive=[];con={}
    for multi in combinations_with_replacement(range(len(pool)),6):
        support=tuple(sorted(set(multi)))
        if len(support)<4:continue
        if support not in con:
            z=rows[[pool[i] for i in support]]
            con[support]=rank_mod(z)==3 and connectivity(z)
        if not con[support]:continue
        # Three copies of any three-qubit pure factor share a rank-three
        # signed logical group, so cannot lift through the physical check.
        common=max(Counter(multi).values())>=3
        comps=[];small=False
        for mask in h:
            s={i for i,k in enumerate(multi) if not (mask>>k)&1}
            if len(s)<3:small=True;break
            if len(s)!=3:continue
            for old in comps[:]:
                if old&s:s|=old;comps.remove(old)
            comps.append(s)
        if small:counts["too_few_right_terms"]+=1;continue
        if any(len(c)>=5 for c in comps):counts["five_in_same_minimal_plane"]+=1;continue
        # Two disjoint minimal triples have planes meeting exactly in w.
        # The complement of one triple therefore also cannot lift q=4.
        if len(comps)>1:counts["two_minimal_planes"]+=1;continue
        if common:counts["only_blocked_upon_physical_lift"]+=1;continue
        counts["open"]+=1;alive.append([int(pool[i]) for i in multi])
    return dict(counts),alive


def verify_right():
    from six_upper_screen import TOPIC
    rec=json.loads((TOPIC.parent/"cs3-five/out/double_triples_full.json").read_text())["decompositions"]
    bs=[]
    for d in rec:bs.append(np.array([[0 if x is None else int(UNITS[x]) for x in t["phase_exponents"]] for t in d["terms"]]))
    joint=Counter(rank_mod(np.vstack((a,b))) for a,b in combinations(bs,2))
    if joint!={5:120}:raise ValueError(f"minimal right planes: {joint}")
    return len(bs)


def main():
    from shared_diagonal_lifts import vector
    import sympy as sp
    u=projected_slice(np.kron(ROOTS[[0,0,0,1]],ROOTS[[0,0,0,1]]),4,[336])
    w=(u.real.astype(np.int64)+256*u.imag.astype(np.int64))%MOD
    ph=stabilizers(3);rows=UNITS[ph]
    pair,full=pools(rows,w)
    if len(pair)!=1:raise ValueError("expected one local secant")
    A=sp.Matrix.hstack(*(vector(ph[i]) for i in pair[0]));b=sp.Matrix([int(z.real)+sp.I*int(z.imag) for z in u])
    coeff=A.gauss_jordan_solve(b)[0]
    if A*coeff!=b:raise ValueError("local coefficient fit")
    triples=verify_right();print("unique pair",pair,"nontrivial flats",len(full),flush=True)
    records=[];total=Counter()
    for j,f in enumerate(full):
        cats,alive=three_constraints(f,rows,w);total.update(cats)
        if alive:records.append(dict(pool=f,candidates=alive))
    result=dict(physical_measured=66816,three_qubit_core=[[int(z.real),int(z.imag)] for z in u],
        three_qubit_rays=len(rows),local_pair=list(pair[0]),complex_coefficients=list(map(str,coeff)),
        minimal_right_triples=triples,right_pair_span_dimension_five=120,
        left_three_flat_count=len(full),size_distribution=dict(Counter(map(len,full))),
        product_bridges_blocked_for_local_dimension_two_or_right_dimension_three=True,
        rank_three_four_categories=total,surviving_three_four=records)
    (OUT/"shared-transverse-product.json").write_text(json.dumps(result,indent=2)+"\n")
    print("flat categories",total,"remaining pools",len(records),flush=True)


if __name__=="__main__":main()
