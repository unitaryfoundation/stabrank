"""All two-copy three-term stabilizer spans, up to explicit target-preserving symmetries."""
from collections import Counter
from itertools import combinations, product, permutations
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import sympy as sp

from span_fusion import OUTPUT_DIR, as_term, exact_matrix

MOD=65537
UNITS=np.array([1,256,MOD-1,MOD-256,0],dtype=np.int64)
PHASE_VALUES=np.array([1,1j,-1,-1j,0],dtype=complex)
INV=np.array([0]+[pow(j,-1,MOD) for j in range(1,MOD)],dtype=np.int64)


def affine_supports(n):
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
    for k,idx in affine_supports(n):
        block=np.full((len(phases[k]),npts),4,dtype=np.uint8)
        block[:,idx]=phases[k]
        blocks.append(block)
    result=np.concatenate(blocks)
    assert len({row.tobytes() for row in result})==len(result)
    return result


def symmetries():
    """Three transpositions on each four-letter copy and copy swap."""
    maps=[]
    for s in (0,1):
        for j in range(3):
            perm=list(range(4))
            perm[j],perm[j+1]=perm[j+1],perm[j]
            maps.append([(4*perm[x//4]+x%4 if s==0 else 4*(x//4)+perm[x%4]) for x in range(16)])
    maps.append([4*(x%4)+x//4 for x in range(16)])
    return maps


def transformed_rows(rays,perm,tphase):
    perm=np.asarray(perm,dtype=np.intp)
    shift=(tphase[perm].astype(np.int32)-tphase)%4
    out=np.empty_like(rays)
    out[:,perm]=np.where(rays==4,4,(rays+shift)%4)
    nonzero=np.argmax(out!=4,axis=1)
    first=out[np.arange(len(out)),nonzero]
    return np.where(out==4,4,(out-first[:,None])%4).astype(np.uint8)


def orbits(rays,phase):
    lookup={row.tobytes():j for j,row in enumerate(rays)}
    maps=np.array([[lookup[row.tobytes()] for row in transformed_rows(rays,p,phase)] for p in symmetries()])
    assert all(len(set(row))==len(rays) for row in maps)
    unseen=set(range(len(rays)))
    out=[]
    while unseen:
        root=min(unseen)
        unseen.remove(root)
        orbit=[root]
        for i in orbit:
            for j in maps[:,i]:
                j=int(j)
                if j in unseen:
                    unseen.remove(j)
                    orbit.append(j)
        out.append(orbit)
    return out


def rank_mod(rows):
    m=np.array(rows,dtype=np.int64)%MOD
    rank=0
    for j in range(m.shape[1]):
        valid=np.flatnonzero(m[rank:,j])
        if not len(valid):
            continue
        idx=int(valid[0])+rank
        m[[rank,idx]]=m[[idx,rank]]
        m[rank]=m[rank]*INV[m[rank,j]]%MOD
        if rank+1<len(m):
            m[rank+1:]=(m[rank+1:]-m[rank+1:,j,None]*m[rank])%MOD
        rank+=1
        if rank==len(m):
            return rank
    return rank


def subsets_for_anchor(anchor,stable,field,red,t):
    a=red[anchor].copy()
    pivot=int(np.flatnonzero(a)[0])
    a=a*INV[a[pivot]]%MOD
    quotient=(red-red[:,pivot,None]*a)%MOD
    start=np.argmax(quotient!=0,axis=1)
    lead=quotient[np.arange(len(red)),start]
    # No target rank-two span with the present anchor. This also calibrates the known two-copy lower bound.
    assert np.flatnonzero(lead==0).tolist()==[anchor]
    reduced=(quotient*INV[lead,None]%MOD).astype(np.uint32)
    keys=reduced.view(np.dtype((np.void,reduced.dtype.itemsize*reduced.shape[1]))).ravel()
    ix=np.argsort(keys)
    duplicate=np.flatnonzero(keys[ix[:-1]]==keys[ix[1:]])
    groups=[]
    if len(duplicate):
        # Identify maximal runs by consecutive positions, not by consecutive ray indices.
        for run in np.split(duplicate,np.flatnonzero(np.diff(duplicate)>1)+1):
            group=[int(y) for y in ix[run[0]:run[-1]+2]]
            if rank_mod(field[[anchor]+group])==3:
                groups.append([anchor]+group)
    return groups


def exact_coeff(x,y,z,t):
    mat=exact_matrix(PHASE_VALUES[np.stack([x,y,z]).T])
    rhs=exact_matrix(PHASE_VALUES[t].reshape(-1,1))
    _,piv=mat.T.rref()
    if len(piv)<3:
        return None
    sol=(mat[list(piv),:].inv() * rhs[list(piv),:]).applyfunc(sp.expand)
    assert (mat*sol-rhs).applyfunc(sp.expand) == sp.zeros(16,1)
    assert all(v!=0 for v in sol)
    return sol


def main():
    start=time.monotonic()
    rays=stabilizers(4)
    assert len(rays)==36720
    local=stabilizers(2)
    assert len(local)==60
    assert all(as_term(PHASE_VALUES[row]) is not None for row in local)
    t=np.array([int(x//4==3)+int(x%4==3) for x in range(16)],dtype=np.uint8)
    field=UNITS[rays]
    tt=UNITS[t]
    red=(field-field[:,0,None]*tt)%MOD
    assert np.all(np.any(red!=0,axis=1))
    cls=orbits(rays,t)
    print("ray_count",len(rays),"orbits",len(cls),flush=True)
    records=[]
    total_triples=0
    group_sizes=Counter()
    gamma_ratios={}
    local_products=0
    for orbit in cls:
        anchor=orbit[0]
        groups=subsets_for_anchor(anchor,rays,field,red,t)
        if not groups:
            continue
        gamma=set()
        ntr=0
        group_terms=[]
        for group in groups:
            group_sizes[len(group)] += len(orbit)
            terms=[]
            for b,c in combinations(group[1:],2):
                sol=exact_coeff(rays[anchor],rays[b],rays[c],t)
                if sol is not None:
                    gamma.add(sol[0])
                    ntr+=1
                    terms.append({"terms":[anchor,b,c],"coefficients":[str(x) for x in sol]})
            group_terms.append({"stabilizer_ids":group,"decompositions":terms})
        # A common group action multiplies every coefficient of this anchor by the same fourth root of unity.
        ratios=sorted({str(sp.cancel(a/b)) for a in gamma for b in gamma})
        gamma_ratios[anchor]=ratios
        a4=exact_matrix(PHASE_VALUES[rays[anchor]].reshape(4,4)).rank()
        local_products += len(orbit)*(a4==1)
        rec={"anchor":anchor,"orbit_size":len(orbit),"schmidt_rank":a4,"group_terms":group_terms,
             "anchor_coefficients":sorted(map(str,gamma)),"coefficient_ratios":ratios}
        records.append(rec)
        total_triples+=len(orbit)*ntr
    assert total_triples%3==0
    assert all(v%3==0 for k,v in group_sizes.items() if k==3)
    canonical_ratios=sorted({str(z) for z in (sp.I,-sp.I,1+sp.I,1-sp.I,(1+sp.I)/2,(1-sp.I)/2)})
    possible_alignments=[]
    for rec in records:
        hit=set(rec["coefficient_ratios"]) & set(canonical_ratios)
        if hit:
            possible_alignments.append([rec["anchor"],sorted(hit)])
    result={"four_qubit_stabilizer_rays":len(rays),"symmetry_orbits":len(cls),
            "two_copy_three_term_decompositions":total_triples//3,
            "incidences_of_rays_with_spans_by_number_of_stabilizers":dict(group_sizes),
            "participating_anchor_orbits":len(records),"participating_rays":sum(r["orbit_size"] for r in records),
            "participating_product_rays":local_products,"possible_coefficient_alignments":possible_alignments,
            "records":records,"seconds":round(time.monotonic()-start,3)}
    (OUTPUT_DIR/"double_classes.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="records"},sort_keys=True),flush=True)


if __name__ == "__main__":
    main()
