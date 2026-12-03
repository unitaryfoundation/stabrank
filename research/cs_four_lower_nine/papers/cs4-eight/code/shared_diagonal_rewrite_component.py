"""Traverse the two-term rewrite component of logical minimum six-term supports."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json
import time

import numpy as np

from shared_diagonal_odd_upper import ROOTS
from shared_diagonal_pair_rewrites import chart,decompose,intrinsic,schmidt
from shared_diagonal_product import cc_symmetries
from shared_diagonal_rewrite_orbits import norm_columns
from two_copy_cut import stabilizers
from two_cut_modular import cell_permutations


def lex_filters(maps,signatures):
    choices=np.arange(len(maps))
    for j in range(maps.shape[1]):
        vals=signatures[maps[choices,j]]
        choices=choices[vals==vals.min()]
    return choices


def canon(cols,first,second,target):
    """Marginal cell multisets filter group elements before the exact row comparison."""
    norm=norm_columns(cols)
    z=norm[:,:,0]+1j*norm[:,:,1]
    g=(z*np.conj(target)).reshape(6,16,8)
    real=g.real.astype('<i4');imag=g.imag.astype('<i4')
    values=np.stack((real,imag),axis=-1)
    cell=np.ascontiguousarray(values.transpose(1,2,0,3))
    v=cell.view(np.dtype((np.void,8))).reshape(16,8,6)
    v=np.ascontiguousarray(np.sort(v,axis=2))
    _,color=np.unique(v.view(np.dtype((np.void,48))),return_inverse=True)
    color=color.reshape(16,8).astype(np.int16)
    def sig(m):
        keys=np.ascontiguousarray(np.sort(m,axis=1)).view(np.dtype((np.void,2*m.shape[1])))
        return np.unique(keys.ravel(),return_inverse=True)[1]
    A=lex_filters(first,sig(color.T));B=lex_filters(second,sig(color))
    aa=np.tile(A,len(B));bb=np.repeat(B,len(A))
    for y in range(16):
        for x in range(8):
            v=color[second[bb,y],first[aa,x]]
            keep=v==v.min()
            aa=aa[keep];bb=bb[keep]
            if len(aa)==1:break
        if len(aa)==1:break
    best=None
    for a,b in zip(aa,bb):
        m=values[:,second[b]][:,:,first[a],:]
        key=b''.join(sorted(row.tobytes() for row in m))
        if best is None or key<best:best=key
    return best


def from_data(v):
    return v[:,:,0]+1j*v[:,:,1]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--seeds',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-visited',type=int,default=1000)
    args=p.parse_args()
    args.directory.mkdir(exist_ok=True,parents=True)
    cache={n:ROOTS[stabilizers(n)] for n in (1,2,3,4)}
    j=np.arange(128)
    t=ROOTS[(2*((j&7)==7)+((j>>3&3)==3).astype(int)+((j>>5)==3).astype(int))%4]
    A=cc_symmetries();B=np.array(list(cell_permutations()))
    # All physical target-preserving relabellings become coordinate permutations
    # after gauging by this full-support target.
    store=[];lookup={};parents=[];queue=[]
    def add(cols,source,depth):
        key=canon(cols,A,B,t)
        if key in lookup:return lookup[key],False
        d=norm_columns(cols)
        z=from_data(d)
        assert np.array_equal(z.sum(axis=0),z.sum(axis=0)[0]*t)
        i=len(store);lookup[key]=i;store.append(d.astype('<i4'));queue.append((i,depth))
        parents.append(source)
        return i,True
    state=args.directory/'component.npz'
    note=args.directory/'component.json'
    steps=[]
    if state.exists() and note.exists():
        meta=json.loads(note.read_text());raw=np.load(state,allow_pickle=False)['weighted']
        assert len(raw)==len(meta['parents'])
        for data,source,depth in zip(raw,meta['parents'],meta['depths']):
            add(from_data(data),source,depth)
        steps=meta['steps']
    else:
        for i,seed in enumerate(json.loads(args.seeds.read_text())):
            data=np.array(seed['weighted_columns'])
            add(from_data(data),{'initial_sample':i},1)
    def save():
        np.savez_compressed(state,weighted=np.stack(store))
        note.write_text(json.dumps({'parents':parents,'depths':[d for i,d in queue],'steps':steps},indent=2)+'\n')
        count=Counter(str(r['rank_multiset']) for r in steps)
        summary={'completed':len(steps),'discovered_entangled_orbits':len(store),
            'unprocessed':len(store)-len(steps),'minimal_depth_counts':dict(Counter(d for i,d in queue)),
            'processed_Schmidt_multisets':dict(count),'processed_local_nullity_at_most_one_subsums':
                sum(r['nullity_at_most_one'] for r in steps),
            'closed_through_all_two_ray_moves':len(steps)==len(store) and
                not any(r['nullity_at_most_one'] for r in steps),
            'checkpoint_sha256':hashlib.sha256(state.read_bytes()).hexdigest(),
            'metadata_sha256':hashlib.sha256(note.read_bytes()).hexdigest()}
        args.out.write_text(json.dumps(summary,indent=2)+'\n')
    while len(steps)<len(queue) and len(steps)<args.max_visited:
        i,depth=queue[len(steps)]
        cols=from_data(store[i])
        groups=[set(intrinsic(v)) for v in cols]
        ranks=sorted(schmidt(v) for v in cols)
        output=[];ntiny=0;product_count=0;vis=Counter()
        for a,b in combinations(range(6),2):
            shared=groups[a]&groups[b]
            null=7-(len(shared).bit_length()-1)
            vis[null]+=1
            if null>4:
                continue
            w=cols[a]+cols[b]
            g=intrinsic(w)
            order,lift=chart(128,g)
            assert np.array_equal(w[order]@lift,w)
            m=len(order).bit_length()-1
            if m<=1:ntiny+=1
            if m==0:raise ValueError('six-term decomposition was compressible')
            opts=decompose(w[order],cache[m])
            for u,lt,v,rt,den in opts:
                x=(u*lt)@lift;y=(v*rt)@lift
                assert np.array_equal(x+y,den*w)
                ncols=[den*cols[j] for j in range(6) if j not in (a,b)]+[x,y]
                if not any(schmidt(z)>1 for z in ncols):
                    product_count+=1
                    continue
                child,new=add(np.array(ncols),{'parent':i,'terms_changed':[a,b]},depth+1)
                output.append(child)
        steps.append({'orbit':i,'depth':depth,'rank_multiset':ranks,'adjacent_entangled_orbits':sorted(set(output)),
                      'product_routes':product_count,'nullity_at_most_one':ntiny,
                      'common_code_nullity':dict(vis)})
        save()
        print(i,'of',len(store),'depth',depth,'neighbors',len(set(output)),'k<=1',ntiny,flush=True)
    save()


if __name__=='__main__':
    main()
