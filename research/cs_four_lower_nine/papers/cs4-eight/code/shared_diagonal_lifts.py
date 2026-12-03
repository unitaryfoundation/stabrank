"""Six-term product branches of a shared two-control Z measurement."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product
from pathlib import Path
import json

import numpy as np
import sympy as sp

from two_copy_cut import INV, MOD, UNITS, orbit_of_triple, stabilizers


def vector(ph):
    units=(sp.Integer(1),sp.I,sp.Integer(-1),-sp.I,sp.Integer(0))
    return sp.Matrix([units[int(j)] for j in ph])


def coefficients(ph,ids,target):
    mat=sp.Matrix.hstack(*(vector(ph[i]) for i in ids))
    v=vector(target)
    _,chosen=mat.T.rref()
    sol=(mat[list(chosen),:].inv()*v[list(chosen),:]).applyfunc(sp.expand)
    assert len(chosen)==len(ids) and all(c!=0 for c in sol)
    assert (mat*sol-v).applyfunc(sp.expand)==sp.zeros(len(v),1)
    return tuple(sol)


def phase_orbit(ph):
    """All unsigned stabilizing Pauli labels, using physical basis phases."""
    m=len(ph)
    keep=[]
    supp=np.flatnonzero(ph!=4)
    for x in range(m):
        shifted=ph[supp^x].astype(int)
        if np.any(shifted==4):continue
        now=ph[supp].astype(int)
        for z in range(m):
            signs=np.array([2*((int(i)&z).bit_count()%2) for i in supp])
            diff=(now-shifted+signs)%4
            if np.all(diff==diff[0]):keep.append(m*x+z)
    assert len(keep)==m
    return tuple(keep)


def q2_pairs(ph,target):
    rows=UNITS[ph]
    w=UNITS[target]
    red=(rows-rows[:,0,None]*w)%MOD
    lead=red[np.arange(len(red)),np.argmax(red!=0,axis=1)]
    assert np.all(lead!=0)
    norm=red*INV[lead,None]%MOD
    classes=defaultdict(list)
    for i,z in enumerate(norm):classes[z.tobytes()].append(i)
    return [tuple(y) for y in classes.values() if len(y)==2], Counter(map(len,classes.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    small,large=stabilizers(3),stabilizers(4)
    u0=np.array([(x&1)*((x>>1&1)+(x>>2&1)) for x in range(8)])
    diagonal=np.array([(x>>2&1)*(1+2*(x&1)) for x in range(8)])
    u1=(u0+diagonal)%4
    w=np.array([int(x%4==3)+int(x//4==3) for x in range(16)])
    upairs,counts=q2_pairs(small,u0)
    pairs1,counts1=q2_pairs(small,u1)
    assert counts==counts1=={1:1050,2:15}
    wtriples=sorted(orbit_of_triple(large,w,(0,36689,25776)))
    small_lookup={r.tobytes():i for i,r in enumerate(small)}
    moved={}
    for i in {i for p in upairs for i in p}:
        first=np.flatnonzero(small[i]!=4)[0]
        dest=np.where(small[i]==4,4,(small[i]+diagonal-diagonal[first])%4).astype(np.uint8)
        moved[i]=small_lookup[dest.tobytes()]
    assert {tuple(sorted(moved[a] for a in p)) for p in upairs}==set(pairs1)

    pair_data=[(p,coefficients(small,p,u0)) for p in upairs]
    triple_data=[(p,coefficients(large,p,w)) for p in wtriples]
    @cache
    def orbit_a(a):return phase_orbit(small[a])
    @cache
    def orbit_b(b):return phase_orbit(large[b])
    local_unsigned_0={orbit_a(i) for pair in upairs for i in pair}
    local_unsigned_1={orbit_a(i) for pair in pairs1 for i in pair}
    assert len(local_unsigned_0)==len(local_unsigned_1)==23
    assert not local_unsigned_0 & local_unsigned_1
    @cache
    def fourth(x,y):return sp.expand((x*y)**4)
    tokens={}
    @cache
    def token(a,b,ax,bx):
        data=(orbit_a(a),orbit_b(b),fourth(ax,bx))
        return tokens.setdefault(data,len(tokens))
    def all_decompositions(sector):
        fixed=[[[tuple(token(a if sector==0 else moved[a], b,ax,bx)
                       for a,ax in zip(aset,avec)) for aset,avec in pair_data]
                 for b,bx in zip(bset,bvec)] for bset,bvec in triple_data]
        by_b={tuple(sorted(left+middle+right))
              for row in fixed for left,middle,right in product(*row)}
        fixed2=[[[tuple(token(a if sector==0 else moved[a],b,ax,bx)
                        for b,bx in zip(bset,bvec)) for bset,bvec in triple_data]
                 for a,ax in zip(aset,avec)] for aset,avec in pair_data]
        by_a={tuple(sorted(left+right)) for row in fixed2 for left,right in product(*row)}
        return by_b,by_a
    minus_b,minus_a=all_decompositions(0)
    plus_b,plus_a=all_decompositions(1)
    minus=minus_b|minus_a
    plus=plus_b|plus_a
    scores={}
    first_match=None
    for k in range(6,0,-1):
        mi={z for s in minus for z in combinations(s,k)}
        ma={z for s in plus for z in combinations(s,k)}
        joint=mi&ma
        scores[str(k)]={'sector_0_submultisets':len(mi),'sector_1_submultisets':len(ma),'common':len(joint)}
        if joint and first_match is None:
            pattern=min(joint)
            left=next(s for s in minus if pattern in combinations(s,k))
            right=next(s for s in plus if pattern in combinations(s,k))
            first_match={'number':k,'pattern':pattern,'left':left,'right':right}
    def control_sector(a):
        z=set(map(int,np.flatnonzero(small[a]!=4)%2))
        return next(iter(z)) if len(z)==1 else None
    census=[{'rays':p,'coefficients':list(map(str,c)),'control_Z_eigenbits':[control_sector(a) for a in p]}
            for p,c in pair_data]
    result={'u0':'i^(x(y+z))','u1':'i^(xy+(1-x)z)','bit_order':'x low, y middle, z high',
            'local_pairs':census,'three_qubit_quotient_line_counts':dict(counts),
            'sector_local_unsigned_orbits':[len(local_unsigned_0),len(local_unsigned_1)],
            'sector_local_unsigned_orbit_intersection':len(local_unsigned_0&local_unsigned_1),
            'minimum_double_triples':len(wtriples),'number_of_token_types':len(tokens),
            'branch_decompositions_before_Pauli_identification':16*15**3+15*16**2-16*15,
            'sector_0_distinct_token_multisets_3_slices':len(minus_b),
            'sector_0_distinct_token_multisets_2_slices':len(minus_a),
            'sector_1_distinct_token_multisets_3_slices':len(plus_b),
            'sector_1_distinct_token_multisets_2_slices':len(plus_a),
            'paired_minimum_sectors':scores,'maximum_matches':first_match}
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print('u pairs',len(upairs),'distinct branch patterns',len(minus),len(plus),
          'largest match',first_match['number'] if first_match else 0)


if __name__=='__main__':
    main()
