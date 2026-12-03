"""Verify all amplitudes of putative seven-qubit six-term sums and identify their orbits."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np
import sympy as sp

from shared_diagonal_conditional_cliques import states
from shared_diagonal_conflict_cliques import digest
from shared_diagonal_product import cc_symmetries
from shared_diagonal_ray_orbits import F
from shared_diagonal_rewrite_component import canon
from shared_diagonal_rewrite_orbits import norm_columns
from two_cut_modular import cell_permutations


ROOT=np.array([1,1j,-1,-1j,0])
TARGET=ROOT[F]
PRIME=65537


@lru_cache(None)
def physical(g):
    a,r=states(np.array([g],dtype=np.uint16));row=r[0]
    labels=a[0]&16383
    local=np.count_nonzero(((labels&120)==0)&(((labels>>7)&120)==0))
    assert local in (1,2,4,8)
    return ROOT[row],int(8//local)


def lift_coeffs(c,den):
    u=np.array(c,dtype=np.int64)*den%PRIME
    u=np.where(u>PRIME//2,u-PRIME,u)
    b=np.rint(u/256).astype(np.int64);a=u-256*b
    return a+1j*b


def exact_weights(h):
    waves=np.array([physical(tuple(s))[0] for s in h['nonbasis_generators']])
    ranks=[physical(tuple(s))[1] for s in h['nonbasis_generators']]
    coords=h['computational_exception_coordinates']
    for den in (1,2,4,8,16,32,64):
        c=lift_coeffs(h['coefficients_mod_65537'],den)
        weighted=c[:,None]*waves;rest=den*TARGET-weighted.sum(axis=0)
        if set(np.flatnonzero(rest))==set(coords):
            extra=np.zeros((len(coords),128),dtype=complex)
            for i,j in enumerate(coords):extra[i,j]=rest[j]
            rows=np.concatenate((weighted,extra))
            assert np.array_equal(rows.sum(axis=0),den*TARGET)
            return rows,ranks+[1]*len(coords)
    rays=list(waves)
    for j in coords:
        v=np.zeros(128,dtype=complex);v[j]=1;rays.append(v)
    cv=lambda z:sp.Matrix([int(x.real)+sp.I*int(x.imag) for x in z])
    v=sp.Matrix.hstack(*map(cv,rays));u=cv(TARGET)
    inds=v.T.rref()[1]
    if len(inds)!=len(rays):return None,[]
    a=(v[list(inds),:].inv()*u[list(inds),:]).applyfunc(sp.expand)
    if (v*a-u).applyfunc(sp.expand)!=sp.zeros(128,1):return None,[]
    den=math.lcm(*(int(sp.denom(y)) for x in a for y in x.as_real_imag()))
    coeff=np.array([complex(*map(int,(den*x).as_real_imag())) for x in a])
    return coeff[:,None]*np.array(rays),ranks+[1]*len(coords)


def main():
    p=ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--new',type=Path,required=True);a=p.parse_args()
    A=cc_symmetries();B=np.array(list(cell_permutations()))
    known={}
    known_src=a.evidence/'shared-diagonal-component-data.npz'
    for i,s in enumerate(np.load(known_src)['weighted']):
        z=s[:,:,0]+1j*s[:,:,1]
        known[canon(z,A,B,TARGET)]=i
    assert len(known)==4
    seen={};new=[];counts=Counter();types=Counter();total=0
    for f in sorted(a.directory.glob('anchor-*.json')):
        r=json.loads(f.read_text())
        for h in r['modular_hits']:
            total+=1;cols,ranks=exact_weights(h)
            if cols is None:counts['modular_only']+=1;continue
            assert len(cols)==6
            types[str(sorted(ranks))]+=1
            if max(ranks)==1:counts['product']+=1;continue
            key=canon(cols,A,B,TARGET)
            if key in known:counts['known_entangled_'+str(known[key])]+=1;continue
            if key not in seen:
                seen[key]=len(new);v=norm_columns(cols)
                new.append({'source_anchor':r['cover_index'],'Schmidt_ranks':ranks,'weighted_columns':v.tolist()})
                a.new.write_text(json.dumps(new)+'\n')
            counts['new_'+str(seen[key])]+=1
    a.new.write_text(json.dumps(new)+'\n')
    out={'modular_six_term_tests_that_passed':total,'all_128_complex_amplitude_checks':sum(counts.values())-counts['modular_only'],
         'identification_counts':dict(counts),'Schmidt_multisets':dict(types),'new_entangled_orbits':len(new),
         'known_orbit_archive_sha256':digest(known_src),'new_representatives_sha256':digest(a.new),
         'source_sha256':digest(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n');print(out)


if __name__=='__main__':
    main()
