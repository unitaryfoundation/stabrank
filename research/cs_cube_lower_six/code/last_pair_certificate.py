"""Intersect exact two-qubit projection obstructions for the last ordered pair."""
import argparse
from fractions import Fraction
from functools import lru_cache
import json
from math import lcm
from pathlib import Path
import random

import numpy as np

from last_pair_lines import columns, constraint, contract, hyperplanes, propose


def conjugate(z):
    return (z[0],-z[1],z[2])


@lru_cache(None)
def parts(z):
    return Fraction(z[0],z[2]),Fraction(z[1],z[2])


def norm(r,i):
    return r*r+i*i


def gram_possible(c,d):
    cr,ci=parts(c); dr,di=parts(d)
    remaining=2-norm(cr,ci)-norm(dr,di)
    tol=3*remaining/64
    return (norm(cr+dr/8-Fraction(18,64),ci+di/8-Fraction(26,64))<=tol and
            norm(dr+cr/8-Fraction(18,64),di+ci/8+Fraction(26,64))<=tol)


def single_gram_possible(d):
    r,i=parts(d)
    return norm(r-Fraction(18,64),i+Fraction(26,64)) <= (2-norm(r,i))/16


def make_pairs(allowed):
    allowed=sorted(d for d in allowed if single_gram_possible(d))
    return [(conjugate(e),d) for e in allowed for d in allowed if gram_possible(conjugate(e),d)]


def gaussian_dot(normals,cols):
    # Inputs are integral. Separated real arithmetic also avoids any complex BLAS tolerance.
    a=normals.real.astype(np.int64); b=normals.imag.astype(np.int64)
    r=cols.real.astype(np.int64); i=cols.imag.astype(np.int64)
    assert np.array_equal(cols,r+1j*i)
    return a@r-b@i,a@i+b@r


def screen(normals,rec,pairs):
    r,i=gaussian_dot(normals,contract(rec))
    kept=[]
    limit=int(max(abs(r).max(),abs(i).max()))
    for c,d in pairs:
        den=lcm(c[2],d[2])
        ur,ui=c[0]*(den//c[2]),c[1]*(den//c[2])
        vr,vi=d[0]*(den//d[2]),d[1]*(den//d[2])
        assert limit*(den+abs(ur)+abs(ui)+abs(vr)+abs(vi))<2**61
        re=den*r[:,0]-ur*r[:,1]+ui*i[:,1]-vr*r[:,2]+vi*i[:,2]
        im=den*i[:,0]-ur*i[:,1]-ui*r[:,1]-vr*i[:,2]-vi*r[:,2]
        if np.any((re==0)&(im==0)):kept.append((c,d))
    return kept


def initial(normals,records):
    allowed=None
    for rec in records:
        assert rec['annihilate']==1
        subset=constraint(normals,rec)
        assert subset is not None
        allowed=subset if allowed is None else allowed & subset
    assert allowed is not None
    return allowed


def scan(normals,records,budget):
    rng=random.Random(118034)
    d=initial(normals,records)
    pairs=make_pairs(d)
    result=dict(inputs=records,coefficient_count=len(d),initial_pairs=len(pairs),cuts=[])
    print('finite coefficients',len(d),'Gram-admissible pairs',len(pairs),flush=True)
    for trial in range(1,budget+1):
        rec=propose(rng,1)
        rec.pop('annihilate');rec.pop('pauli')
        nxt=screen(normals,rec,pairs)
        if len(nxt)<len(pairs):
            rec['trial']=trial;rec['survivors']=len(nxt)
            result['cuts'].append(rec)
            print('trial',trial,'pairs',len(nxt),flush=True)
            pairs=nxt
        if not pairs:break
    result['remaining']=pairs
    return result


def verify(normals,data):
    d=initial(normals,data['inputs'])
    pairs=make_pairs(d)
    assert len(d)==data['coefficient_count'] and len(pairs)==data['initial_pairs']
    for rec in data['cuts']:
        pairs=screen(normals,rec,pairs)
        assert len(pairs)==rec['survivors']
    assert json.loads(json.dumps(pairs))==data['remaining']
    print('replayed',len(data['cuts']),'cuts, remaining',len(pairs))
    return pairs


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lines',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--verify',type=Path)
    ap.add_argument('--budget',type=int,default=3000)
    args=ap.parse_args()
    normals=hyperplanes()
    assert len(normals)==1500
    if args.verify:
        verify(normals,json.loads(args.verify.read_text()))
    else:
        records=json.loads(args.lines.read_text())['branches'][0]['records']
        result=scan(normals,records,args.budget)
        args.out.write_text(json.dumps(result,indent=1)+'\n')
