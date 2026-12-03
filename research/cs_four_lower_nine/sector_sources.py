"""Rebuild the source ranks used by the signed transfers in the five seven-qubit sectors."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def table(out,name):
    return json.loads((out/name).read_text())


def projected_three(groups,target,sm):
    """Project onto each three-check group and use the least physical point in each coset."""
    points=np.arange(64)
    unique={}
    for start in range(0,len(groups),256):
        g=groups[start:start+256]
        z=(g&63)[:,:,None];x=(g>>6&63)[:,:,None];sign=(g>>12)[:,:,None]
        chart=np.all((points^x)>=points,axis=1)&np.all((x!=0)|((sm.PC[z&points]&1)==sign),axis=1)
        assert np.all(chart.sum(axis=1)==8)
        reps=np.broadcast_to(points,chart.shape)[chart].reshape(len(g),1,8)
        src=x^reps
        values=np.sum(sm.ROOT[(sm.PC[x&z]+2*sm.PC[z&src]+2*sign)%4]*target[src],axis=1)
        assert np.all(np.any(values,axis=1))
        for v in values:
            anchor=v[np.flatnonzero(v)[0]];w=np.r_[v*anchor.conjugate()]
            integers=np.r_[w.real,w.imag].astype(int)
            unique[tuple(integers//np.gcd.reduce(abs(integers)))]=v
    return list(unique.values())


def extra_graph(tmp,out,tag,rec,positive,joint,target,sectors,tr,sm):
    p=int(positive['positive']);g=np.array([0,p]);chart=sm.section(6,g)
    assert chart.tolist()==positive['five_quotient_coordinates']
    w=sm.project(6,g,chart,target);f=np.array(positive['five_amplitudes'])
    assert np.array_equal(w,f[:,0]+1j*f[:,1])
    hooks=np.unique(sm.quotient(6,g,chart,np.flatnonzero(joint[p])))
    # A rank-five four-qubit descendant also rules out a solution of length below five.
    assert hooks[0]==0 and 1024 not in hooks and len(hooks)>1
    flags=np.zeros(2048,'u1');flags[hooks[1:]^1024]=1
    hist,rays=sectors.count_rays(tmp,5,flags);assert hist==positive['five_rref_counts']
    mats=np.array([sm.state(5,gs) for gs in rays])
    six=((np.array(rays)>>5&31)<<6)|(np.array(rays)&31)|((np.array(rays)>>10)<<12)
    ancilla=np.column_stack((six,np.full(len(six),32)))
    killers=[0]*8192
    for j,h in enumerate(ancilla):
        for q in sm.group(6,h)[1:]^4096:killers[q]|=1<<j
    witness=np.loadtxt(out/f'review-projection-five-cascade-{tag}-p{p}-witness.tsv',dtype=int,ndmin=2)
    assert len(witness)==positive['seed_triple_codes']
    a,b,c=witness.T;ab=sm.multiply(6,a,b)
    groups=np.column_stack((np.zeros(len(a),int),a,b,c,ab,sm.multiply(6,a,c),sm.multiply(6,b,c),sm.multiply(6,ab,c)))
    assert np.all(np.diff(np.sort(groups&4095,axis=1),axis=1)>0)
    three=projected_three(groups,np.r_[w,np.zeros(32)],sm)
    first=tr.three_status(tmp,three)
    unresolved=[v for v,possible in zip(three,first,strict=True) if possible]
    if unresolved:
        payload=str(len(unresolved))+"\n"+"\n".join(
            " ".join(f"{int(z.real)} {int(z.imag)}" for z in v) for v in unresolved)+"\n"
        proc=subprocess.run([tmp/"rank3-second",tmp/"conditional.bin","--three"],
                            input=payload,text=True,capture_output=True,check=True)
        high=list(map(int,proc.stdout.split()))
        assert high==[1]*len(unresolved),(tag,p,len(unresolved),high.count(0))
    allbits=(1<<len(rays))-1;adj=[allbits^(1<<i) for i in range(len(rays))]
    bans=set()
    for row in groups[:,1:]:
        kill=0
        for q in row:kill|=killers[q]
        bans.add(kill)
    for kill in bans:
        for i in tr.bits(kill):adj[i]&=~kill
    assert sum(k.bit_count() for k in adj)//2==positive['surviving_pair_edges']
    leaves=0
    def finish(chosen,possible):
        nonlocal leaves
        if len(chosen)==5:
            leaves+=1
            assert sm.outside(mats[chosen],w)
            return
        while possible.bit_count()+len(chosen)>=5:
            bit=possible&-possible;possible^=bit;i=bit.bit_length()-1
            finish([*chosen,i],possible&adj[i])
    finish([],allbits);assert leaves==positive['complete_five_cliques_checked']
    return dict(signed_codes=len(witness),distinct_three_qubit_vectors=len(three),
                confirmed_by_second_prime=len(unresolved),complete_five_cliques=leaves)


def run(root):
    rc=root/'release_candidate';out=root/'out'
    sys.path.insert(0,str(rc/'sectors'));sys.path.insert(0,str(rc/'transverse'))
    import verify_sectors as sectors
    import verify_sources as tr
    import sector_math as sm
    from verify_provenance import parent_tag
    edges={r['id']:r for r in map(json.loads,(out/'six-rank-via-five-clifford.jsonl').read_text().splitlines())}
    require=defaultdict(set);extra=set();direct=set()
    for src in out.glob('review-projection-*-seven-final.json'):
        for i,row in table(out,src.name)['all_sources'].items():
            if row['method'].startswith('five-qubit child'):
                require[row['source']].add(int(row['witness']['source_measured_logical']))
            elif row['method']=='explicit Clifford child':
                item=edges[int(i)]['reference'];require[item['source']].add(int(item['logical_measurement']))
            elif row['method']=='existing certified six-qubit rank':
                extra.add(int(i))
            elif row['method']=='five-qubit incidence':
                direct.add(int(i))
            else:raise ValueError(row)
    # These seven complete stages and the fifteen transverse classes are worked in the parent.
    fresh=extra-set(tr.GRAPHS+tr.SPARSE+tr.IDENTITIES)
    assert fresh=={539,575,705,944,977,1061,1138}
    assert direct=={421,431,457,657,1066}
    parents=defaultdict(dict)
    for key,qs in require.items():parents[parent_tag(key)][key]=qs
    graphs={};remaining={};quick={}
    with tempfile.TemporaryDirectory(prefix='cs4-sector-sources-') as d:
        tmp=Path(d);tr.setup(tmp,root)
        subprocess.run(["c++","-O3","-std=c++17",root/"code/four_through_three.cpp","-o",tmp/"rank3-second"],check=True)
        with np.load(rc/'sectors/four_tables.npz') as db:
            rays=np.r_[sm.ROOT,0][db['phase']]
            (tmp/'conditional.bin').write_bytes(db['conditional'].tobytes())
            orbits=table(out,'review-projection-two-check-orbit-certificates.json')['physical_orbits']
            for i in sorted(fresh):
                name=f'quick-six-o{i}-proof.json';spec=table(out,name);inputs=[]
                for seed,n,cap in spec['batches']:
                    path=out/f'quick-six-o{i}-batch-{seed}-{n}-{cap}.npz'
                    with np.load(path) as f:count=len(f['good_four_signed_generators'])
                    inputs.append(dict(source=path.name,source_sha256=sha256(path.read_bytes()).hexdigest(),count=count))
                record=dict(four_qubit_inputs=inputs,source=name,sha256=sha256((out/name).read_bytes()).hexdigest())
                ans=tr.verify_one(tmp,out,i,record,orbits[i]['physical_signed_checks'],rays,'cover')
                quick[i]=ans;print('six',i,ans['remaining_six_rays'],flush=True)
        for tag,srcs in sorted(parents.items()):
            g,pt,v,maps=sectors.marked_maps(out,tag)
            for name,labels in sorted(srcs.items()):
                doc=table(out,name)
                if name.endswith('-intrinsic.json'):
                    actual=[x for x in doc['tested_classes'] if x['complex_lower_six'] and x['measured'] in labels]
                    assert {x['measured'] for x in actual}==labels
                    if name[:-5] in sectors.STAGES.values():continue
                    joint,n,mass=sectors.full_joint(out,tag,doc,maps)
                    count=sectors.descend_five(tmp,joint,v,actual)
                    remaining[name]={'five_qubit_seeds':len(labels),'checked_five_qubit_rays':count}
                else:
                    base=table(out,doc['physical_stage']+'.json')
                    joint,n,mass=sectors.full_joint(out,tag,base,maps);rows=[x for x in doc['results'] if x['positive'] in labels]
                    assert {x['positive'] for x in rows}==labels and all(x['every_five_clique_excluded'] for x in rows)
                    case='o'+str(doc['physical_case'])
                    graphs[case]={r['positive']:extra_graph(tmp,out,case,base,r,joint,v,sectors,tr,sm) for r in rows}
                print('transfer',name,len(labels),flush=True)
    return dict(extra_six_qubit_sources=quick,extra_five_qubit_sources=remaining,five_qubit_graphs=graphs,
                direct_two_plane_orbits=sorted(direct))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    p=ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--output',type=Path);args=p.parse_args()
    result=run(args.root.resolve());encoded=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.write_text(encoded)
    print('Verified all additional six- and five-qubit transfer sources.')
