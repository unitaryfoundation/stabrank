"""Necessary physical lift-character equations in all seven CCZ diagonal orientations."""

from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json

import numpy as np

from shared_diagonal_entangled_lifts import from_ccz
from shared_diagonal_pair_rewrites import intrinsic
from shared_diagonal_product import cc_symmetries
from shared_diagonal_ray_filter import groups
from shared_diagonal_two_check import monomial_maps


def orientations():
    out=np.zeros(32768,dtype=np.uint8)
    for p in range(16384):
        x=p>>7;z=p&7
        if x&120:continue
        for a in range(1,8):
            if (x==0 and not((a&z).bit_count()&1)) or (x==a and ((a&z).bit_count()&1)):
                out[p]|=1<<(a-1)
    out[16384:]=out[:16384]
    return out


DIAGONAL=orientations()


def audit():
    # Four times U, where U sends CCZ to the active three-qubit odd-sector target.
    eye=np.zeros((8,128),dtype=complex);eye[:,:8]=np.eye(8)
    qt=from_ccz(eye)[:,:8]
    assert np.array_equal(qt.conj()@qt.T,16*np.eye(8))
    # U-dagger |000> recovers U-dagger Z U as its unsigned stabilizer.
    inferred={(x<<3)|z for x,z,s in intrinsic(qt[:,0].conj())}
    expect={(x<<3)|z for x in range(8) for z in range(8)
            if DIAGONAL[(x<<7)|z]&(1<<(6-1))}
    assert inferred==expect and len(expect)==8
    perms=monomial_maps(3,cc_symmetries(),np.array([0]*7+[2]))
    exact={tuple(sorted(map(int,g[list(expect)]%64))) for g in perms}
    model={tuple((x<<3)|z for x in range(8) for z in range(8) if DIAGONAL[(x<<7)|z]&(1<<(a-1)))
           for a in range(1,8)}
    assert exact==model and len(exact)==7
    assert all(np.count_nonzero(DIAGONAL[:16384]&(1<<j))==128 for j in range(7))
    return {'canonical_physical_diagonal_three_qubit_unsigned':sorted(expect),'physical_canonical_a':6,
            'canonical_orbit_size':len(exact),'local_diagonal_orbit_members':sorted(map(list,exact))}


@lru_cache(maxsize=512)
def position(g):
    tab=groups(np.array([g],dtype=np.uint16))[0]
    return {int(q):j for j,q in enumerate(tab)}


def compatibility(gens,allowed_mask=127):
    ls=[position(tuple(g)) for g in gens]
    pairs=[]
    for i,j in combinations(range(len(ls)),2):
        s=ls[i].keys()&ls[j].keys()
        labels=np.array(sorted(s),dtype=np.int32)
        flags=DIAGONAL[labels]
        for k in range(7):
            if (allowed_mask>>k)&1 and 2*np.count_nonzero(flags&(1<<k))<len(labels):
                allowed_mask^=1<<k
        if not allowed_mask:return 0
        for p in s-{0}:
            row=(ls[i][p]<<(7*i))|(ls[j][p]<<(7*j))
            pairs.append((row,int(DIAGONAL[p])))
    passed=0
    rhs=1<<(7*len(gens))
    for k in range(7):
        b=1<<k
        if not(allowed_mask&b):continue
        piv={}
        for row,mask in pairs:
            if mask&b:continue
            w=row|rhs
            while w&~rhs:
                t=(w&~rhs).bit_length()-1
                if t not in piv:piv[t]=w;break
                w^=piv[t]
            if w==rhs:break
        else:
            passed|=b
    return passed


def filter_pool(fixed,candidates):
    m=compatibility(fixed)
    if not m or not len(candidates):return np.empty(0,dtype=np.int32),m
    fs=[position(tuple(g)) for g in fixed]
    membership=np.full((len(fs),32768),-1,dtype=np.int16)
    for j,pos in enumerate(fs):
        for p,r in pos.items():membership[j,p]=r
    rhs=1<<(7*(len(fs)+1))
    def impose(piv,w):
        while w&~rhs:
            t=(w&~rhs).bit_length()-1
            if t not in piv:piv[t]=w;return True
            w^=piv[t]
        return w!=rhs
    initial=[{} for _ in range(7)]
    for i,j in combinations(range(len(fs)),2):
        for h in (fs[i].keys()&fs[j].keys())-{0}:
            for k in range(7):
                if (m>>k)&1 and not (int(DIAGONAL[h])>>k)&1:
                    row=(fs[i][h]<<(7*i))|(fs[j][h]<<(7*j))|rhs
                    assert impose(initial[k],row)
    take=[]
    for st in range(0,len(candidates),512):
        gen=candidates[st:st+512];tab=groups(gen)
        mask=np.full(len(gen),m,dtype=np.uint8)
        have=membership[:,tab]>=0
        di=DIAGONAL[tab]
        for k in range(7):
            bit=1<<k
            if not m&bit:continue
            internal=(di&bit)!=0
            bad=np.zeros(len(gen),bool)
            for i in range(len(fs)):
                bad|=2*np.count_nonzero(have[i]&internal,axis=1)<np.count_nonzero(have[i],axis=1)
            for i,j in combinations(range(len(fs)),2):
                bad|=np.any(have[i]&have[j]&~internal,axis=1)
            mask[bad]&=np.uint8(127^bit)
        for i in np.flatnonzero(mask):
            eq=[]
            for j in range(len(fs)):
                for v in np.flatnonzero(have[j,i,1:])+1:
                    h=tab[i,v]
                    row=(int(membership[j,h])<<(7*j))|(int(v)<<(7*len(fs)))|rhs
                    eq.append((int(DIAGONAL[h]),row))
            for k in range(7):
                bit=1<<k
                if not mask[i]&bit:continue
                piv=initial[k].copy()
                if all(impose(piv,row) for dm,row in eq if not dm&bit):
                    take.append(st+int(i));break
    return np.array(take,dtype=np.int32),m


def main():
    p=ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.write_text(json.dumps(audit(),indent=2)+'\n');print(audit())


if __name__=='__main__':
    main()
