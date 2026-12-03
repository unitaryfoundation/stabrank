"""Local three-dimensional spans in six product expansions of CCZ tensor CS^2."""

from collections import Counter,defaultdict
from itertools import combinations,combinations_with_replacement,permutations,product
from pathlib import Path
import argparse
import json

import numpy as np

from two_copy_cut import INV,MOD,UNITS,rank_mod,stabilizers
from two_cut_flat_census import canonical_basis


def cc_symmetries():
    maps=[]
    for basis in permutations(range(1,8),3):
        span=[0]
        for a in basis:span+= [x^a for x in span]
        if len(set(span))!=8:continue
        for t in range(8):maps.append([x^t for x in span])
    assert len(maps)==1344 and len({tuple(x) for x in maps})==1344
    return np.array(maps,dtype=np.intp)


def cc_arrays():
    ph=stabilizers(3)
    w=np.array([0]*7+[2],dtype=np.int16)
    gauged=np.where(ph==4,4,(ph-w)%4).astype(np.int16)
    first=gauged[np.arange(len(gauged)),np.argmax(gauged!=4,axis=1)]
    gauged=np.where(gauged==4,4,(gauged-first[:,None])%4)
    packed=np.array([5**i for i in range(8)],dtype=np.int64)
    ids=gauged@packed
    order=np.argsort(ids);ordered=ids[order]
    maps=[]
    for p in cc_symmetries():
        changed=gauged[:,p]
        first=changed[np.arange(len(changed)),np.argmax(changed!=4,axis=1)]
        codes=np.where(changed==4,4,(changed-first[:,None])%4)@packed
        idx=np.searchsorted(ordered,codes)
        assert np.all(ordered[idx]==codes)
        maps.append(order[idx])
    return ph,UNITS[ph],UNITS[w],np.array(maps,dtype=np.int16)


def flat_reps(rows,w,maps):
    ids={}; red=(rows-rows[:,0,None]*w)%MOD
    periods=np.min(maps,axis=0)
    for a in np.unique(periods):
        pivot=np.flatnonzero(red[a])[0]
        r=(red-red[:,pivot,None]*(red[a]*INV[red[a,pivot]]%MOD))%MOD
        head=r[np.arange(len(r)),np.argmax(r!=0,axis=1)]
        norm=(r*INV[head,None]%MOD).astype(np.uint32)
        keys=norm.view(np.dtype((np.void,32))).ravel()
        anchors=np.flatnonzero(head==0)
        order=np.argsort(keys)
        for group in np.split(order,np.flatnonzero(keys[order[:-1]]!=keys[order[1:]])+1):
            if head[group[0]]==0 or len(group)+len(anchors)<4:continue
            pool=tuple(sorted(map(int,np.r_[anchors,group])))
            if rank_mod(rows[list(pool)])<3:continue
            moved=np.sort(maps[:,pool],axis=1)
            j=np.lexsort(tuple(moved[:,k] for k in reversed(range(len(pool)))))[0]
            can=tuple(map(int,moved[j]))
            ids[can]=True
    return sorted(ids)


def three_lines(ids,rows,w):
    selected=rows[list(ids)]
    masks=set()
    for i,j in combinations(range(len(ids)),2):
        pair=selected[[i,j]]
        if rank_mod([*pair,w])==2:continue
        m=sum(1<<k for k,b in enumerate(selected) if rank_mod([*pair,b])==2)
        masks.add(m)
    return masks


def connectivity(rays):
    rows=np.array(rays)
    r=rank_mod(rows)
    basis=next(group for group in combinations(range(len(rows)),r) if rank_mod(rows[list(group)])==r)
    # A fundamental circuit joins exactly the coordinates used in the basis.
    edges=[{i} for i in basis]
    for j,ray in enumerate(rows):
        if j in basis:continue
        new={j}
        for a,i in enumerate(basis):
            test=list(basis);test[a]=j
            if rank_mod(rows[test])==r:
                new.add(i)
        for block in edges[:]:
            if new&block:new|=block;edges.remove(block)
        edges.append(new)
    return len(edges)==1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    ph,rows,w,maps=cc_arrays()
    pools=flat_reps(rows,w,maps)
    print('pools',len(pools),Counter(map(len,pools)),flush=True)
    records=[]
    for ids in pools:
        masks=three_lines(ids,rows,w)
        counts=Counter()
        live=[]
        connectivity_cache={}
        for multi in combinations_with_replacement(range(len(ids)),6):
            support=tuple(sorted(set(multi)))
            if support not in connectivity_cache:
                rr=rows[[ids[i] for i in support]]
                connectivity_cache[support]=len(support)>=4 and rank_mod(rr)==3 and connectivity(rr)
            if not connectivity_cache[support]:continue
            survivors=[set(i for i,j in enumerate(multi) if not m>>j&1) for m in masks]
            if min(map(len,survivors))<3:counts['short_branch']+=1;continue
            components=[]
            for elem in survivors:
                if len(elem)!=3:continue
                con=elem.copy()
                for c in components[:]:
                    if con&c:con|=c;components.remove(c)
                components.append(con)
            if len(components)>1 or any(len(c)>=5 for c in components):
                counts['minimum_triples_incompatible']+=1;continue
            sizes=tuple(sorted(map(len,components)))
            counts[str(sizes)]+=1
            live.append([multi,sizes])
        records.append({'pool':ids,'categories':dict(counts),'surviving':live})
    result={'scope':'p=3,q=4 six-term product branches only, through target CCZ affine symmetries',
            'pool_orbits':len(pools),'records':records}
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(Counter(k for r in records for k,n in r['categories'].items() for _ in range(n)))


if __name__=='__main__':
    main()
