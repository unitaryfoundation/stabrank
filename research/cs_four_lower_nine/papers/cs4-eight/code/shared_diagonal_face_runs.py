"""Checkpoint the complete fixed-product-branch character search by orbit."""

from pathlib import Path
from itertools import chain,permutations,product
import argparse
import hashlib
import json
import subprocess
import sys
import time

import numpy as np

from shared_diagonal_lifts import q2_pairs
from two_copy_cut import stabilizers

HERE=Path(__file__).resolve().parents[1]


def orbit_maps():
    ph=stabilizers(3)
    z=np.arange(8)
    u=(z&1)*((z>>1&1)+(z>>2&1))
    pairs,_=q2_pairs(ph,u)
    ids={row.tobytes():j for j,row in enumerate(ph)}
    pair_ids={a:j for j,a in enumerate(pairs)}
    all_rays=set(chain.from_iterable(pairs))
    q=np.arange(16);parity=(q&1)^(q>>2&1);keep=np.flatnonzero(parity==0)
    def logical(x):return (x&3)|((x>>1)&4)
    def gauge(x):return ((x&3)==3).astype(int)+((x>>2)==3).astype(int)
    result=set()
    for pa,pb,sw in product(permutations(range(4)),permutations(range(4)),range(2)):
        left,right=np.array(pa)[q&3],np.array(pb)[q>>2]
        perm=(left<<2|right) if sw else (right<<2|left)
        if np.any(parity[perm]!=parity):continue
        a,b=logical(keep),logical(perm[keep])
        diff=(gauge(perm[keep])-gauge(keep))%4
        moved={}
        for j in all_rays:
            rr=np.empty(8,dtype=np.uint8);v=ph[j,a]
            rr[b]=np.where(v==4,4,(v+diff)%4)
            first=rr[np.flatnonzero(rr!=4)[0]]
            cc=np.where(rr==4,4,(rr.astype(int)-int(first))%4).astype(np.uint8)
            moved[j]=ids[cc.tobytes()]
        result.add(tuple(pair_ids[tuple(sorted(moved[j] for j in p))] for p in pairs))
    assert len(result)==64
    return tuple(sorted(result))


def manifest():
    group=orbit_maps()
    counts={}
    for p in product(range(15),repeat=3):
        can=min(tuple(g[j] for j in p) for g in group)
        counts[can]=counts.get(can,0)+1
    base=json.loads((HERE/'out'/'shared-diagonal-characters.json').read_text())['records'][0]
    allowed={tuple(p) for p in base['surviving_pair_multisets']}
    rows=[{'pairs':p,'orbit_size':n,'first_four_allowed':tuple(sorted(p)) in allowed}
          for p,n in sorted(counts.items())]
    assert len(rows)==160 and sum(counts.values())==3375
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--binary',type=Path,required=True)
    parser.add_argument('--status',type=Path,required=True)
    parser.add_argument('--chunk',type=int,default=256)
    parser.add_argument('--manifest-only',action='store_true')
    parser.add_argument('--only-orbit',type=int)
    args=parser.parse_args()
    args.directory.mkdir(exist_ok=True,parents=True)
    rows=manifest()
    (args.directory/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('orbits',len(rows),'first-four-pass',sum(x['first_four_allowed'] for x in rows),flush=True)
    if args.manifest_only:return
    progress={'physical_symmetry_orbits':len(rows),'passed_four_qubit_necessary_conditions':sum(
        x['first_four_allowed'] for x in rows),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),Path(__file__).with_name('shared_diagonal_face_input.py'),
                  Path(__file__).with_name('shared_diagonal_faces.cpp')]},'completed':[]}
    start=time.perf_counter()
    def save():
        progress['latest_run_seconds']=round(time.perf_counter()-start,3)
        tmp=args.status.with_suffix('.tmp');tmp.write_text(json.dumps(progress,indent=2)+'\n');tmp.replace(args.status)
    for idx,row in enumerate(rows):
        if not row['first_four_allowed'] or (args.only_orbit is not None and args.only_orbit!=idx):continue
        folder=args.directory/('orbit-'+str(idx))
        pairs=list(map(str,row['pairs']))
        if not (folder/'input.json').exists():
            subprocess.run([sys.executable,str(Path(__file__).with_name('shared_diagonal_face_input.py')),
                            '--pairs',*pairs,'--directory',str(folder)],check=True,stdout=subprocess.DEVNULL)
        combined=None
        for first in range(0,4913,args.chunk):
            stop=min(first+args.chunk,4913)
            target=folder/f'face-counts-{first}-{stop}.json'
            if not target.exists():
                progress['current']={'orbit':idx,'pairs':row['pairs'],'next_outer_index':first}
                save()
                subprocess.run([str(args.binary),str(folder),str(first),str(stop)],check=True,
                               stdout=subprocess.DEVNULL)
            datum=json.loads(target.read_text())
            if datum['first']!=first or datum['stop']!=stop:raise ValueError('wrong shard range')
            if combined is None:combined={k:list(datum[k]) for k in ('tested','passed')}
            else:
                for k in ('tested','passed'):
                    combined[k]=[a+b for a,b in zip(combined[k],datum[k])]
        rec=dict(row,orbit=idx,**combined)
        progress['completed'].append(rec);progress['current']=None;save()
        print(idx,pairs,'depth-7',rec['passed'][-1],flush=True)


if __name__=='__main__':main()
