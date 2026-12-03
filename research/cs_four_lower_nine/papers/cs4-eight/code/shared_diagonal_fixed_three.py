"""Exact three-largest-ray completion on unresolved, physically oriented two-ray cells."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import struct
import subprocess

import numpy as np

from shared_diagonal_conditional_cliques import states
from shared_diagonal_conflict_cliques import digest
from shared_diagonal_fixed_two_solve import distance
from shared_diagonal_pair_graph import fourth_bans,third_bans
from shared_diagonal_physical_characters import filter_pool
from shared_diagonal_ray_orbits import F,Group
from shared_diagonal_second_orbits import gauge,ray_orbits,stabilizer


def flatten(pair_arrays,gi):
    return np.unpackbits(np.bitwise_or.reduce(pair_arrays[gi],axis=0).view(np.uint8),
                         bitorder='little').astype(bool)


def can_follow(a,b,c,idx,tab,ph,sm,score,table5,table4,table3):
    # The listed rows already satisfy both one-ray and two-fixed-ray criteria.
    ban=flatten(table5,c)
    ban|=third_bans(table4,a,c);ban|=third_bans(table4,b,c)
    ban|=fourth_bans(table3,[a,b,c])
    ans=np.flatnonzero((sm<sm[idx])|((sm==sm[idx])&(score<=score[idx])))
    ans=ans[ans!=idx]
    return ans[~np.any(ban[tab[ans]],axis=1)]


def main():
    p=ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    for name in ('firsts','cover','remaining','neighbors','pairs','triples','quadruples','builder','solver','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--max-neighbors',type=int,default=3000);p.add_argument('--clique-cap',type=int,default=25000000)
    p.add_argument('--archive-inputs',action='store_true')
    p.add_argument('--only',type=int,nargs='*');a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True)
    allg=np.load(a.cover)['generators'];rs=json.loads(a.firsts.read_text())['records']
    ab=[(r['first'],b['basis']) for r in rs for b in r['representatives']]
    ids=json.loads(a.remaining.read_text())['not_closed_indices']
    if a.only:ids=[j for j in ids if j in a.only]
    pool={r['cover_index']:r for r in map(json.loads,a.neighbors.open()) if r['cover_index'] in ids}
    gp=Group();pairs,triples,quad=[np.memmap(f,dtype='<u8',mode='r',shape=(32768,512))
                                  for f in (a.pairs,a.triples,a.quadruples)]
    build=subprocess.Popen([str(a.builder),str(a.pairs),str(a.triples),'--fixed-three-pipe'],
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    tmp=a.directory/'input.bin';hitlog=a.directory/'hits.jsonl'
    try:
        for index in ids:
            first,b=ab[index];d=np.array(pool[index]['examples'],dtype=np.uint16);assert not pool[index]['capped']
            gs=np.vstack([allg[first],b]);fixed,fp=states(gs)
            ts=[];ws=[]
            for s in range(0,len(d),1024):
                t,w=states(d[s:s+1024]);ts.append(t);ws.append(w)
            tab=np.concatenate(ts);ws=np.concatenate(ws);gauged=gauge(ws);sm=np.count_nonzero(ws<4,axis=1)
            roots=np.array([1,1j,-1,-1j,0]);total=roots[gauged].sum(axis=1)
            score=(128*(total.real**2+total.imag**2)/sm).astype(np.int32)
            required=distance(*fp)
            cand=np.flatnonzero(4*sm>=required)
            order,generators=stabilizer(gp,*gauge(fp))
            rep,sz=ray_orbits(gauged[cand],generators,gp)
            pos=cand[rep]
            orbit={'fixed_pair_index':index,'fixed_first_cover_index':first,'fixed_second_basis':b,
                   'symmetry_group_order':order,'symmetry_generators':generators,'possible_raw_third_rays':len(cand),
                   'third_orbits':len(pos),'representatives':[{'index':int(j),'orbit_size':int(n),'basis':d[j].tolist()}
                      for j,n in zip(pos,sz)]}
            (a.directory/f'pair-{index:05d}-orbits.json').write_text(json.dumps(orbit)+'\n')
            print('pair',index,len(cand),len(pos),order,'residual',required,flush=True)
            for serial,idx in enumerate(pos):
                number=index*100000+serial
                dest=a.directory/f'anchor-{number:010d}.json'
                archive=a.directory/f'anchor-{number:010d}.npz'
                if dest.exists() and (not a.archive_inputs or archive.exists()):
                    old=json.loads(dest.read_text())
                    if old['category'] not in ('size_cap','clique_cap') or (
                        old['max_neighbors']>=a.max_neighbors and old['clique_cap']>=a.clique_cap):continue
                group_c=tab[idx,1:];base=np.vstack((gs,d[idx]))
                yes=can_follow(fixed[0,1:],fixed[1,1:],group_c,idx,tab,ws,sm,score,pairs,triples,quad)
                f4,orientation=filter_pool(base,d[yes])
                yes=yes[f4]
                z={'cover_index':first,'fixed_pair_index':index,'third_orbit':serial,'third_input_index':int(idx),
                   'fourth_candidates':len(yes),'orientation_mask':int(orientation),'modular_hits':[],
                   'max_neighbors':a.max_neighbors,'clique_cap':a.clique_cap}
                if not len(yes):
                    z['category']='no_fourth_nonbasis'
                    if a.archive_inputs:np.savez_compressed(archive,generators=base.astype('<u2'),graph=np.empty((0,0),dtype='<u8'))
                elif len(yes)>a.max_neighbors:z['category']='size_cap'
                else:
                    g=np.vstack((base,d[yes]));tt=np.vstack((fixed,tab[idx],tab[yes]));wave=np.vstack((fp,ws[idx],ws[yes]))
                    n=len(g);width=(n+63)//64
                    build.stdin.write(struct.pack('<I',n)+tt[:,1:].astype('<u2').tobytes());build.stdin.flush()
                    raw=build.stdout.read(8*n*width);assert len(raw)==8*n*width
                    adj=np.frombuffer(raw,dtype='<u8').reshape(n,width)
                    if a.archive_inputs:np.savez_compressed(archive,generators=g.astype('<u2'),graph=adj)
                    for fixed_j in range(3):
                        for v in range(fixed_j+1,n):assert int(adj[fixed_j,v>>6])&(1<<(v&63))
                    with tmp.open('wb') as out:
                        out.write(struct.pack('<I',n));out.write(wave.tobytes());out.write(F.astype('u1').tobytes());out.write(raw)
                    check=subprocess.run([str(a.solver),str(tmp),str(hitlog),str(a.clique_cap),'3'],text=True,capture_output=True,check=True)
                    status=json.loads(check.stdout);z['solver']=status
                    z['category']='clique_cap' if status['capped'] else 'exact_clique_search'
                    for h in map(json.loads,hitlog.read_text().splitlines()):
                        h['nonbasis_generators']=g[h['indices']].tolist();z['modular_hits'].append(h)
                dest.write_text(json.dumps(z)+'\n')
                if serial%50==0 or z['modular_hits']:print(index,serial,len(yes),z['category'],len(z['modular_hits']),flush=True)
    finally:
        build.stdin.close();build.stdout.close();assert build.wait()==0
    results=[json.loads(f.read_text()) for f in sorted(a.directory.glob('anchor-*.json'))]
    hist=Counter(r['category'] for r in results)
    out={'fixed_pair_indices':ids,'third_orbits_processed':len(results),'statuses':dict(hist),
         'not_closed':[[r['fixed_pair_index'],r['third_orbit']] for r in results if r['category'] in ('clique_cap','size_cap')],
         'all_modular_six_term_hits':sum(len(r['modular_hits']) for r in results),
         'sources_sha256':{f.name:digest(f) for f in (a.firsts,a.cover,a.remaining,a.neighbors,a.pairs,a.triples,
                                                  a.quadruples,a.builder,a.solver,Path(__file__))}}
    a.out.write_text(json.dumps(out,indent=2)+'\n');print(hist,out['all_modular_six_term_hits'])


if __name__=='__main__':
    main()
