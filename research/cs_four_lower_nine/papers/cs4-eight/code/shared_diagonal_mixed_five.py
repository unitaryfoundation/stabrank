"""Rank-five tests for three-qubit postselections tensor an untouched CS."""

from argparse import ArgumentParser
from collections import deque
import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import sympy as sp

from shared_diagonal_product import cc_symmetries


HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'out'
spec=importlib.util.spec_from_file_location('mixed_check_dependencies',OUT/'review-projection-core-five.py')
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
direct=core.direct


def phase_polys():
    j=np.arange(8)
    bits=np.array([(j>>s)&1 for s in range(3)])
    quad=np.array([bits[0]*bits[1],bits[0]*bits[2],bits[1]*bits[2]])
    return np.array([(np.array(l)@bits+2*np.array(q)@quad)%4
                     for l in product(range(4),repeat=3) for q in product(range(2),repeat=3)])


def local_maps(state):
    """All three-qubit computational monomial Clifford symmetries, modulo phase."""
    phases=phase_polys()
    first=np.flatnonzero(state)[0]
    roots=np.array([1,1j,-1,-1j])
    reduced=roots[(phases-phases[:,first,None])%4]
    norm=state.real**2+state.imag**2
    maps={}
    for per in cc_symmetries():
        if np.any(norm[per]!=norm):
            continue
        lhs=state[per]*state[first]
        rhs=state[per[first]]*state
        for k in np.flatnonzero(np.all(reduced*rhs==lhs,axis=1)):
            values=tuple(map(int,per)),tuple(map(int,phases[k]))
            maps[values]=values
    return sorted(maps)


def short_generators(maps):
    identity=(tuple(range(8)),(0,)*8)
    known={identity}
    out=[]
    def times(a,b):
        p,q=a
        r,s=b
        new=tuple(p[i] for i in r)
        phases=[(s[j]+q[r[j]])%4 for j in range(8)]
        return new,tuple((e-phases[0])%4 for e in phases)
    for a in maps:
        if a in known:
            continue
        out.append(a)
        queue=deque(known)
        while queue:
            w=queue.popleft()
            for g in out:
                t=times(g,w)
                if t not in known:
                    known.add(t)
                    queue.append(t)
    assert known==set(maps)
    return out


def maps5(h):
    allmaps=local_maps(h)
    gens=short_generators(allmaps)
    j=np.arange(32)
    mon=[]
    for p,q in gens:
        mon.append(((j&24)|np.array(p)[j&7],np.array(q)[j&7]))
    for a in range(3):
        p=np.arange(4)
        p[a],p[a+1]=p[a+1],p[a]
        b=p[j>>3]
        mon.append(((j&7)|(b<<3),(b==3).astype(int)-((j>>3)==3)))
    whole=np.kron(np.array([1,1,1,1j]),h)
    maps=[]
    first=np.flatnonzero(whole)[0]
    roots=np.array([1,1j,-1,-1j])
    for perm,q in mon:
        assert np.all(whole[perm]*whole[first] ==
                      whole[perm[first]]*whole*roots[(q-q[first])%4])
        maps.append(core.induce_on_paulis(perm,q))
    return whole,maps,len(allmaps)


def explicit_candidate(line,target):
    groups=[list(map(int,t.strip(',').split(','))) for t in re.findall(r'\[([0-9,]+)\]',line)]
    roots=np.array([1,1j,-1,-1j])
    j=np.arange(32)
    def apply(v,label):
        sign=label%2
        x,z=divmod(label//2,32)
        old=j^x
        pr=np.array([((x&z).bit_count()+2*(int(k)&z).bit_count()+2*sign)%4 for k in old])
        return v+v[old]*roots[pr]
    rays=[]
    for g in groups:
        for k in range(32):
            v=np.eye(32,dtype=complex)[k]
            for p in g:
                v=apply(v,p)
            if np.any(v):
                v=v/v[np.flatnonzero(v)[0]]
                assert np.all(np.isin(v,[0,1,1j,-1,-1j]))
                rays.append(v)
                break
        else:
            raise ValueError('empty stabilizer group')
    def exact(v):
        return sp.Matrix([int(z.real)+sp.I*int(z.imag) for z in v])
    A=sp.Matrix.hstack(*map(exact,rays))
    _,indices=A.T.rref()
    if len(indices)!=len(groups):
        raise ValueError('dependent proposed witness')
    t=exact(target)
    sol=(A[list(indices),:].inv()*t[list(indices),:]).applyfunc(sp.expand)
    if (A*sol-t).applyfunc(sp.expand)!=sp.zeros(32,1):
        return None
    return {'signed_generators_twice_unsigned_plus_sign':groups,
            'unnormalized_canonical_column_coefficients':[str(c) for c in sol]}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--indices',nargs='+',type=int,required=True)
    parser.add_argument('--rank-three',type=Path,required=True)
    parser.add_argument('--prefix',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    data=json.loads((OUT/'shared-diagonal-projected-three.json').read_text())['eligible_representatives']
    codes=direct.five.physical_codes()
    records=json.loads(args.out.read_text()) if args.out.exists() else []
    completed={r['logical_seed_index'] for r in records}
    for i in args.indices:
        if i in completed:
            continue
        wd=args.directory/f'seed-{i}'
        wd.mkdir(exist_ok=True)
        rec=data[i]
        h=np.array([a+1j*b for a,b in rec['logical_three_qubit_amplitudes']])
        target,maps,local=maps5(h)
        # Keep scores lossless in the full integer prefix checker.
        assert 32*np.vdot(target,target).real<2**31
        ids=direct.five.orbit_partition(codes,maps)
        reps=np.unique(ids)
        path=wd/'certified-representatives.npz'
        if path.exists():
            pack=np.load(path)
            assert np.array_equal(pack['all_representatives'],reps)
            accept=pack['rank_at_least_four']
        else:
            passed=direct.decide_slices(target,codes[reps],args.rank_three)
            accept=reps[passed]
            np.savez_compressed(path,all_representatives=reps,rank_at_least_four=accept)
        good=np.isin(ids,accept)
        direct.five.HERE=wd
        prefix=wd/'review-projection-five-prefix-wmix.bin'
        direct.five.write_prefix_input('mix',target,maps,codes[good])
        log=wd/'prefix.log'
        start=time.monotonic()
        with log.open('w') as output:
            proc=subprocess.run([str(args.prefix),str(prefix),str(wd/'firsts.tsv'),
                '2500000','0','0','2500000','1'],stdout=output,check=False)
        line=log.read_text().splitlines()[-1]
        if proc.returncode not in (0,3):
            raise RuntimeError(line)
        positive=explicit_candidate(line,target) if proc.returncode==3 else None
        if proc.returncode==0 and 'skipped 0 final leaves' not in line:
            raise ValueError('unfinished dictionary search')
        report={'logical_seed_index':i,'physical_local_source':rec,
                'source_monomial_stabilizer_order':local,'signed_symmetry_generators':len(maps),
                'projector_orbits':len(reps),'rank_four_good_orbits':len(accept),
                'physical_rank_four_codes':int(good.sum()),'prefix_decision':line,
                'certified_rank_at_least_six':proc.returncode==0,
                'at_most_five_exact_witness':positive,'positive_witness_checked_all_complex_amplitudes':bool(positive),
                'prefix_search_seconds':round(time.monotonic()-start,3),
                'inputs_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (path,prefix,Path(__file__),args.prefix,args.rank_three)}}
        records.append(report)
        args.out.write_text(json.dumps(records,indent=2)+'\n')
        print(i,len(reps),len(accept),int(good.sum()),line,'exact upper',bool(positive),flush=True)


if __name__=='__main__':
    main()
