"""Complete seven-qubit stabilizer-ray cover under the monomial symmetry of CCZ CS CS."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import combinations,permutations
from pathlib import Path
import json
import time

import numpy as np

from shared_diagonal_conflict_cliques import digest
from shared_diagonal_product import cc_symmetries


Q=7
J=np.arange(128,dtype=np.uint8)
E=np.array([1<<j for j in range(7)])
F=(2*((J&7)==7)+((J>>3&3)==3).astype(int)+(J>>5==3).astype(int))%4


def linear_basis(space):
    cols=[];span=[0]
    for p in sorted(map(int,space)):
        if p not in span:
            cols.append(p);span+=[q^p for q in span]
    return cols,np.array(span,dtype=np.uint8)


def subspaces(k):
    for piv in combinations(range(7),k):
        free=[(j,b) for j,t in enumerate(piv) for b in range(t+1,7) if b not in piv]
        for pat in range(1<<len(free)):
            rows=[1<<u for u in piv]
            for j,(i,b) in enumerate(free):
                if pat>>j&1:rows[i]|=1<<b
            span=[0]
            for v in rows:span+=[q^v for q in span]
            yield bytes(sorted(span))


def packed(a):
    return np.sum(a.astype(np.uint64)<<(7*np.arange(7,dtype=np.uint64)),axis=-1)


class Group:
    def __init__(self):
        cc=np.array([p for p in cc_symmetries() if p[0]==0],dtype=np.uint8)
        cs=np.array([p for p in permutations(range(4)) if p[0]==0],dtype=np.uint8)
        assert len(cc)==168 and len(cs)==6
        self.perms=np.array([c[J&7] | ((b[J>>5]<<3)|(a[(J>>3)&3]<<5) if sw else
                                          (a[(J>>3)&3]<<3)|(b[J>>5]<<5))
                             for sw in (0,1) for c in cc for a in cs for b in cs],dtype=np.uint8)
        keys=packed(self.perms[:,E]);self.order=np.argsort(keys);self.keys=keys[self.order]
        assert len(np.unique(keys))==len(keys)==12096
        self.id=int(self.order[np.searchsorted(self.keys,packed(E.astype(np.uint8)))])
        self.cache={}
    def multiply(self,i):
        if i not in self.cache:
            val=packed(self.perms[i][self.perms[:,E]])
            j=np.searchsorted(self.keys,val)
            assert np.array_equal(self.keys[j],val)
            self.cache[i]=self.order[j].astype(np.int16)
        return self.cache[i]
    def generators(self,full):
        seen={self.id};gens=[];maps=[]
        for h in full:
            if int(h) in seen:continue
            gens.append(int(h));maps.append(self.multiply(int(h)))
            queue=list(seen)
            for g in queue:
                for p in maps:
                    v=int(p[g])
                    if v not in seen:seen.add(v);queue.append(v)
            if len(seen)==len(full):break
        assert seen==set(map(int,full))
        return gens
    def supports(self,k):
        todo=set(subspaces(k));total=len(todo)
        while todo:
            row=min(todo);w=np.frombuffer(row,dtype=np.uint8)
            all_im=np.sort(self.perms[:,w],axis=1)
            as_bytes=np.ascontiguousarray(all_im).view(np.dtype((np.void,len(w)))).ravel()
            orbit={bytes(v) for v in np.unique(as_bytes)}
            assert orbit<=todo;todo-=orbit
            full=np.flatnonzero(np.all(all_im==w,axis=1))
            assert len(full)*len(orbit)==len(self.perms)
            yield w,len(orbit),full,total


def quotient_system(rows,width):
    basis={}
    def eliminate(v):
        for p,r in sorted(basis.items(),reverse=True):
            if v&(1<<p):v^=r
        return v
    for r in rows:
        v=eliminate(r)
        if v:basis[v.bit_length()-1]=v
    free=[j for j in range(width) if j not in basis]
    def compress(v):
        v=eliminate(v)
        return sum(((v>>b)&1)<<i for i,b in enumerate(free))
    def stretch(q):
        return sum(((q>>i)&1)<<b for i,b in enumerate(free))
    return free,compress,stretch


def binary_span(cols,bits=32):
    values=np.zeros(1<<len(cols),dtype=np.uint32 if bits==32 else np.uint8)
    for j,b in enumerate(cols):values[1<<j:2<<j]=values[:1<<j]^b
    return values


class Phase:
    def __init__(self,basis,embed,gp,full):
        self.k=k=len(basis);self.embed=embed;self.gp=gp;self.full=full
        self.inv=np.zeros(128,dtype=np.uint8);self.inv[embed]=np.arange(len(embed))
        self.units=[1<<j for j in range(k)]
        self.pairs=list(combinations(range(k),2))
        self.width=k+len(self.pairs)
        self.function=F[embed]
        self.monomials=[]
        points=np.arange(len(embed))
        for i in range(k):self.monomials.append(((points>>i)&1).astype(np.int8))
        for i,j in self.pairs:self.monomials.append(2*((points>>i)&(points>>j)&1).astype(np.int8))
        self.monomials=np.array(self.monomials,dtype=np.int8).reshape(self.width,len(embed))
        self.plus=[];self.mats=[]
        for j in range(k):
            p=points^(1<<j)
            self.plus.append(self.polar(self.function-self.function[p]))
        self.free,self.compress,self.stretch=quotient_system(self.plus,self.width)

    def polar(self,q):
        t=np.asarray(q,dtype=np.int32)
        diag=[int(t[x]-t[0]) for x in self.units]
        v=sum((h&1)<<j for j,h in enumerate(diag))
        for n,(i,j) in enumerate(self.pairs):
            h=int(t[(1<<i)|(1<<j)]-t[1<<i]-t[1<<j]+t[0])
            assert h%2==0
            v|=((h//2)&1)<<(self.k+n)
        return v
    def values(self,b,l=0):
        bits=np.array([(b>>j)&1 for j in range(self.width)],dtype=np.int8)
        h=bits@self.monomials
        for i in range(self.k):
            if (l>>i)&1:h+=2*self.monomials[i]
        return h%4
    def symbol(self,q):
        q=(q-q[0])%4
        b=self.polar(q)
        l=sum((int(q[x])//2)<<j for j,x in enumerate(self.units))
        assert np.array_equal(self.values(b,l),q)
        return b,l
    def logical(self,i):
        return self.inv[self.gp.perms[i][self.embed]]
    def maps(self,gens):
        maps=[]
        for gi in gens:
            p=self.logical(gi)
            base=self.function-self.function[p]
            offset=self.polar(base)
            columns=[self.polar(self.monomials[h,p]) for h in self.free]
            cols=[self.compress(c) for c in columns]
            # The restriction of every discarded translation remains in the discarded space.
            for tr in self.plus:assert self.compress(self.polar(self.values(tr)[p]))==0
            maps.append(binary_span(cols)^self.compress(offset))
        return maps
    def polar_orbits(self,gens):
        maps=self.maps(gens)
        u=np.arange(1<<len(self.free),dtype=np.uint32);d=u
        for m in maps:assert len(np.unique(m))==len(u)
        while True:
            d2=d.copy()
            for m in maps:np.minimum(d2,d[m],out=d2)
            if np.array_equal(d2,d):break
            d=d2
        reps,sz=np.unique(d,return_counts=True)
        return [self.stretch(int(y)) for y in reps],sz


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--dimensions',nargs='+',type=int,default=list(range(8)))
    args=ap.parse_args();args.directory.mkdir(parents=True,exist_ok=True)
    gp=Group()
    for k in args.dimensions:
        for idx,(w,orbit,full,total) in enumerate(gp.supports(k)):
            work=args.directory/f'k{k}-s{idx:03d}.npz';meta=work.with_suffix('.json')
            if meta.exists() and work.exists():continue
            start=time.monotonic();basis,embed=linear_basis(w)
            phase=Phase(basis,embed,gp,full);gens=gp.generators(full)
            polars,sizes=phase.polar_orbits(gens)
            mult=orbit*(1<<(7-k))*(1<<(phase.width-len(phase.free)))
            cover=np.array(sizes,dtype=np.uint64)*mult
            full_count=int(sum(map(int,cover)))*(1<<k)
            expected=orbit*(1<<(7-k))*(1<<(phase.width+k))
            assert full_count==expected
            np.savez_compressed(work,ambient_basis=np.array(basis,dtype=np.uint8),
                polar_representatives=np.array(polars,dtype=np.uint32),polar_cover_sizes=cover)
            rec={'support_dimension':k,'direction_class':idx,'support_direction_orbit':orbit,
                 'linear_stabilizer_order':len(full),'direction_classes_ambient_total':total,
                 'linear_generators':gens,'translation_polar_rank':phase.width-len(phase.free),
                 'quotient_polar_bits':len(phase.free),'polar_orbits':len(polars),
                 'character_cover_size':len(polars)*(1<<k),'physical_rays_covered':expected,
                 'seconds':round(time.monotonic()-start,4),'sha256':digest(work)}
            meta.write_text(json.dumps(rec,indent=2)+'\n')
            print(k,idx,orbit,len(full),len(phase.free),len(polars),rec['character_cover_size'],flush=True)
    rows=[json.loads(p.read_text()) for p in sorted(args.directory.glob('k*-s*.json'))]
    count=sum(r['physical_rays_covered'] for r in rows)
    totals=Counter()
    for r in rows:totals[r['support_dimension']]+=r['support_direction_orbit']
    all_rays=128
    for a in range(1,8):all_rays*=2**a+1
    complete=count==all_rays
    out={'scope':'Unrestricted seven-qubit pure stabilizer rays under target-preserving monomial Cliffords of CCZ CS CS.',
         'exact_polar_orbits_within_each_direction':True,'all_characters_retained':True,
         'covered_ray_count':count,'full_ray_count':all_rays,'complete':complete,
         'character_cover_size':sum(r['character_cover_size'] for r in rows),
         'direction_orbits':len(rows),'linear_direction_counts':dict(totals),'records':rows,
         'source_sha256':digest(Path(__file__))}
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    print('complete',complete,'counts',count,all_rays,'representatives with characters',out['character_cover_size'])


if __name__=='__main__':
    main()
