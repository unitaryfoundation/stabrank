"""Constrain an arbitrary complex coefficient by two-qubit stabilizer contractions.

Inputs are the unnormalised physical amplitude columns T, A=1, B=(-1)^Q.
Randomness only proposes circuits. A saved circuit is checked over Gaussian integers.
"""
import argparse
from fractions import Fraction
from itertools import combinations
import json
from math import gcd
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "pauli_branches"))
from verify import local_stabilizers


def hyperplanes():
    rays = local_stabilizers()
    triples = rays[np.array(list(combinations(range(60), 3)))]
    def det(a):
        u,v,w = a.transpose(1, 2, 0)
        return u[0]*(v[1]*w[2]-v[2]*w[1])-u[1]*(v[0]*w[2]-v[2]*w[0])+u[2]*(v[0]*w[1]-v[1]*w[0])
    normals = np.column_stack([(-1)**i * det(triples[:, :, [j for j in range(4) if j != i]])
                               for i in range(4)])
    normals = normals[np.any(normals, axis=1)]
    assert len(normals) == 33300
    # Projective normalization by conjugating the first nonzero entry and clearing its content.
    p = normals[np.arange(len(normals)), np.argmax(normals != 0, axis=1)]
    integral = normals*p.conj()[:,None]
    coords = np.column_stack((integral.real, integral.imag)).astype(np.int64)
    coords //= np.gcd.reduce(abs(coords), axis=1)[:,None]
    distinct = np.unique(coords,axis=0)
    return distinct[:,:4]+1j*distinct[:,4:]


def columns():
    k = np.array([sum(((x >> (2*j)) & 3)==3 for j in range(3)) for x in range(64)])
    return np.column_stack((1j**k,np.ones(64),(-1)**k))


def killing_pauli(which, x):
    # X^x stabilizes A. CZ on each block maps this stabilizer to its counterpart for B.
    z = 0 if which==1 else ((x & 21)<<1) | ((x & 42)>>1)
    offset = sum(((x >> (2*j)) & 3)==3 for j in range(3)) if which==2 else 0
    phase = (2*offset - (x&z).bit_count())%4
    assert phase in (0,2)
    return x,z,(-1 if phase==0 else 1)


def contract(record,logical=2):
    cols=columns()
    idx=np.arange(64)
    if record.get('pauli'):
        x,z,sg=record['pauli']
        phase=np.array([sg * 1j**(((x&z).bit_count()+2*(a&z).bit_count())%4) for a in range(64)])
        cols=cols+(phase[:,None]*cols)[idx^x]
        assert not np.any(cols[:,record['annihilate']])
    for kind,a,b in record['circuit']:
        bit=1<<a
        if kind=='H':
            l=idx[(idx&bit)==0]; r=l^bit
            plus=cols[l]+cols[r]; minus=cols[l]-cols[r]
            cols[l]=plus; cols[r]=minus
        elif kind=='S':
            cols[(idx&bit)!=0]*=1j
        else:
            assert kind=='CX'
            cols=cols[idx^np.where(idx&bit,1<<b,0)]
        assert np.max(abs(cols.real))+np.max(abs(cols.imag)) < 2**29
    width=1<<logical
    start=width*record['outcome']
    return cols[start:start+width]


def ratio(a,b):
    nr,ni,dr,di=map(int,(a.real,a.imag,b.real,b.imag))
    n=dr*dr+di*di
    r=nr*dr+ni*di; i=ni*dr-nr*di
    g=gcd(gcd(abs(r),abs(i)),n)
    return (r//g,i//g,n//g)


def constraint(normals,record):
    out=contract(record)
    if not np.any(out[:,3-record['annihilate']]):
        return None
    # sum of integral products; all intermediates fit in the integer-exact range of binary64.
    assert np.max(abs(out.real)+abs(out.imag))*np.max(abs(normals.real)+abs(normals.imag))*4<2**50
    ab=normals @ out[:,[0,3-record['annihilate']]]
    if np.any((ab[:,0]==0)&(ab[:,1]==0)):
        return None
    return {ratio(a,b) for a,b in ab if b}


def propose(rng,which):
    gates=[]
    for _ in range(48):
        a,b=rng.sample(range(6),2)
        gates.append([rng.choice(('H','S','CX','CX')),a,b])
    return {'annihilate':which,'pauli':killing_pauli(which,rng.randrange(1,64)),
            'circuit':gates,'outcome':rng.randrange(16)}


def search(normals,which,budget):
    rng=random.Random(63241+which)
    remaining=None; records=[]
    for trial in range(1,budget+1):
        rec=propose(rng,which)
        s=constraint(normals,rec)
        if s is None:continue
        overlap=s if remaining is None else s & remaining
        if remaining is not None and overlap==remaining:continue
        remaining=overlap
        rec['trial']=trial
        rec['admissible_for_this_contraction']=len(s)
        rec['intersection_size']=len(remaining)
        records.append(rec)
        print('killed',which,'trial',trial,'admissible',len(s),'intersection',len(remaining),flush=True)
        if not remaining or remaining=={(0,0,1)}:break
    return dict(annihilate=which,trials=trial,records=records,
                remaining=None if remaining is None else sorted(remaining))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--budget',type=int,default=600)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    n=hyperplanes()
    print(len(n),'distinct two-qubit hyperplanes',flush=True)
    results=[search(n,w,args.budget) for w in (1,2)]
    args.out.write_text(json.dumps(dict(distinct_hyperplanes=len(n),branches=results),indent=1)+'\n')
