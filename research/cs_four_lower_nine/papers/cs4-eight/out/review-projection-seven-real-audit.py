"""Reconstruct an actual seven-qubit dictionary in an independent affine Pauli frame."""
from argparse import ArgumentParser
from collections import Counter
from functools import cache
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import json
import subprocess
import time

import numpy as np


HERE=Path(__file__).resolve().parent
def source(name):
    s=spec_from_file_location(name,HERE/f'review-projection-{name}.py');m=module_from_spec(s);s.loader.exec_module(m);return m

trans=source('transverse-final');base=source('six-new-audit');WORK=base.WORK


def affine_frame(p, q):
    xp,zp=(p>>8)&255,p&255;x,z=(q>>8)&255,q&255;sq=q>>16;sp=p>>16
    if (((xp&z)^(x&zp)).bit_count()&1):return -1
    pivot=xp.bit_length()-1;assert pivot>=0
    f=(x>>pivot)&1;dx=x^(f*xp)
    delete=lambda t:((t>>(pivot+1))<<pivot)|(t&((1<<pivot)-1))
    xx,zz=delete(dx),delete(z^(f*zp))
    phase=(x&z).bit_count()+2*sq-f*((xp&zp).bit_count()+2*sp+2*(dx&zp).bit_count())-(xx&zz).bit_count()
    assert phase%2==0
    return (xx<<7)|zz|(((phase//2)&1)<<14)


def check_physical_action(p, q, native):
    a=base.audit;gg=[0,p];pts=a.section(8,gg);actual={}
    for i,j in enumerate(pts):
        for g in gg:
            k,s=a.action(8,g,j);actual[k]=i,s
    for i,j in enumerate(pts):
        k,s=a.action(8,q,j);ix,ex=actual[k];assert a.action(7,native,i)==(ix,(s-ex)%4)


def logical_in_parent(gg, q):
    a=base.audit;order=a.section(8,gg);rep={}
    for i,y in enumerate(order):
        for h in gg:
            yy,e=a.action(8,h,y)
            if yy in rep:assert rep[yy]==(i,e)
            rep[yy]=i,e
    action=[]
    for i,y in enumerate(order):
        z,e=a.action(8,q,y);j,f=rep[z];action.append((j,(e-f)%4))
    x,phase=action[0];z=0
    for k in range(6):
        d=(action[1<<k][1]-phase)%4;assert d%2==0;z|=(d//2)<<k
    s=(phase-(x&z).bit_count())%4;assert s%2==0;label=(x<<6)|z|((s//2)<<12)
    assert action==[a.action(6,label,i) for i in range(64)];return label


@cache
def source_parent(name,pid):
    tag='six-12288-20480' if pid==126 else f'six-o{pid}'
    spec=json.loads((HERE/(tag+'.json')).read_text());maps=np.fromfile(HERE/(tag+'-symmetries.bin'),dtype='<u2',offset=4).reshape(-1,8192)
    g=base.generated(8,spec['measured']);v,_=base.rf.res.six(spec['measured']);base.check_maps(maps,v)
    low=json.loads((HERE/name).read_text())
    if 'tested_classes' in low:good={r['measured'] for r in low['tested_classes'] if r['complex_lower_six']}
    else:good={r['positive'] for r in low['results'] if r['every_five_clique_excluded']}
    return g,maps,good


def provenance(ids,canon):
    via=json.loads((HERE/'six-rank-via-five-children.json').read_text());low=via['rank_at_least_six_by_id'];sources=via['sources']
    tomography=json.loads((HERE/'six-rank-via-five-clifford-audit.json').read_text());viaCliff=set(tomography['verified_rank_six_orbits'])
    direct={canon[trans.pair_key(*r['signed_measured_generators'])]:r for r in json.loads((HERE/'two-check-direct-incidence.json').read_text())}
    complete=set()
    for key in ('d2t0s0','d0t2s1'):
        data=np.load(HERE/f'shared-{key}-physical-code-ids.npz');complete.update(map(int,data['id'][data['status']==6]))
    out={};modes=Counter()
    for idx in ids:
        if str(idx) in low:
            u=next(iter(low[str(idx)]));pid=sources[u['source']]['physical_parent'];g,m,good=source_parent(u['source'],pid)
            assert set(g)==set(base.generated(8,u['physical_three_basis'][:2]))
            p=u['source_measured_logical'];assert p in good
            for k in u['logical_symmetry_word']:p=int(m[k,p])
            assert p==u['actual_measured_logical']==logical_in_parent(g,u['physical_three_basis'][2]);tg=base.generated(8,u['physical_three_basis'])
            dg=base.generated(8,u['physical_two_basis']);assert set(dg)<=set(tg) and canon[trans.pair_key(*u['physical_two_basis'])]==idx
            out[idx]=dict(method='five-qubit child, signed physical lift checked',source=u['source'],witness=u)
        elif idx in viaCliff:out[idx]=dict(method='explicit Clifford child',source='six-rank-via-five-clifford-audit.json')
        elif idx in direct:out[idx]=dict(method='five-qubit incidence',source='two-check-direct-incidence.json')
        elif idx in complete:out[idx]=dict(method='direct six-qubit recovery',source='shared six-qubit source classes')
        else:
            candidates=[HERE/f'quick-six-o{idx}-proof.json',HERE/f'review-projection-six-pair-o{idx}-audit.json',HERE/'physical-rank-seven-codes.json'];valid=[]
            for f in candidates:
                if not f.exists():continue
                r=json.loads(f.read_text());ok=any(e['id']==idx for e in r) if isinstance(r,list) else r.get('rank_at_least_six',False) or (r.get('possible_small')==[] and not r.get('prime_257_extra_spans'))
                if ok:valid.append(f.name)
            assert valid,idx;out[idx]=dict(method='existing certified six-qubit rank',source=valid)
        modes[out[idx]['method']]+=1
    return dict(all_sources=dict(sorted(out.items())),source_modes=dict(modes))


def run(name):
    t=time.perf_counter();versions=[f for f in HERE.glob(f'seven-real-{name}-*.json') if not f.name.endswith('-six-test.json')]
    ref=min(versions,key=lambda f:json.loads(f.read_text())['admissible_rays'])
    r=json.loads(ref.read_text());p=r['measured'];selected=r['classes']
    records=json.loads((HERE/'review-projection-two-check-orbit-certificates.json').read_text())['physical_orbits']
    canon={trans.pair_key(*u['physical_signed_checks']):u['id'] for u in records};assert len(canon)==1189
    low=np.load(HERE/'review-projection-physical-rank-at-most-four.npz')['keys'];legacy=np.load(HERE/f'review-projection-classified-{name}.npz');primary=np.load(HERE/f'seven-sector-{name}.npz')
    transform=np.full(32768,-1,int);transform[0]=0;transform[16384]=16384
    flags=np.zeros(32768,'u1');shared=flags.copy();qdata=legacy['q'];other=legacy['mate'];idx=primary['orbit_ids'];secondary=primary['logical_measured']
    small=set(map(int,low));S=set(selected)
    for j,(q,b,i,h) in enumerate(zip(qdata,other,idx,secondary)):
        q,b,i,h=map(int,(q,b,i,h));assert trans.mul(p,q)==b
        n=affine_frame(p,q);assert n==affine_frame(p,b) and n>=0
        if j%521==0:check_physical_action(p,q,n)
        assert canon[trans.pair_key(p,q)]==i;transform[h]=n
        if i in S:flags[n^16384]=1
        a,b,_=sorted((p,q,b));big=((a<<17)|b) not in small;assert big==bool(legacy['status'][j]>=5)==bool(primary['status'][j]>=5)
        if big:shared[n^16384]=1
    assert np.array_equal(np.sort(transform),np.arange(32768)) and np.array_equal(transform[:16384]^16384,transform[16384:])
    prim=np.fromfile(WORK/ref.stem/'ban.bin',dtype='u1');assert sha256(prim.tobytes()).hexdigest()==r['flag_sha256'] and np.array_equal(prim,flags[transform])
    f=HERE/f'review-projection-{name}-signed-bans.bin';f.write_bytes(flags.tobytes());traced=provenance(selected,canon)
    # The complete list furnished by the affine-support implementation is
    # independently verified by counting all 3|4 entanglement strata.
    rays=[]
    for file in sorted((WORK/ref.stem).glob('d*-all.jsonl')):
        for l in file.open():rays.extend(x[1:] for x in json.loads(l)['high'])
    sets=[];wkeys=set()
    for rec in rays:
        old=base.generated(7,rec);native=base.generated(7,transform[rec]);assert set(native)==set(transform[old]) and not np.any(flags[native]);key=tuple(sorted(native));assert key not in wkeys;wkeys.add(key);sets.append(set(x for x in native if shared[x]))
    assert len(sets)==r['admissible_rays'];total=len(rays)*(len(rays)-1)//2
    surviving=[];dist=Counter()
    for i,g in enumerate(sets):
        for j,h in enumerate(sets[:i]):
            d=len(g&h);dist[d]+=1
            if not d:surviving.append((i,j))
    assert not surviving
    result=dict(physical_p=p,known_rank_six_double_classes=len(selected),signed_single_forbidden=int(flags.sum()),native_sha256=sha256(flags.tobytes()).hexdigest(),
                complete_physical_two_class_check=len(qdata),physical_rank_five_double_labels=int(shared.sum()),primary_rays_verified=len(rays),
                conflicting_pairs=total,surviving_pairs=len(surviving),shared_certified_signed_count_histogram=dict(sorted(dist.items())),**traced)
    file=HERE/f'review-projection-{name}-seven-final.json';file.write_text(json.dumps(result,indent=2)+'\n');print(name,'flags',int(flags.sum()),'pairs',total,flush=True)
    count=[]
    for e in range(4):
        tm=time.perf_counter();z=subprocess.run([WORK.parent/'cs4-review-seven-schmidt','3','4',str(e),f],capture_output=True,text=True,check=True);row=list(map(int,z.stdout.split()));count.append(dict(entanglement=e,raw=row,seconds=round(time.perf_counter()-tm,3)))
        print(name,e,row[-1],flush=True)
    assert sum(x['raw'][-1] for x in count)==len(rays)
    result['schmidt_cover']=count;result['seconds']=round(time.perf_counter()-t,3);file.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    c=ArgumentParser();c.add_argument('name');run(c.parse_args().name)
