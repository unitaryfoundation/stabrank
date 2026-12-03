"""Portable double-diagonal verifier. All local I/O except this distribution lies under --work."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np


HERE=Path(__file__).resolve().parent


def digest(path):
    h=sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def guard(ok,detail):
    if not ok: raise ValueError(detail)


def load(path):
    return json.loads(Path(path).read_text())


class Replay:
    def __init__(self,work,compiler):
        self.w=work.resolve()
        self.w.mkdir(exist_ok=True,parents=True)
        self.work=self.w/'replay'
        self.work.mkdir(exist_ok=True)
        self.problem=self.w/'research/problems/cs4-eight'
        self.code=self.problem/'code'
        self.out=self.problem/'out'
        self.scratch=self.w/'scratch/cs4-reading'
        self.compiler=compiler
        self.steps=[]
        self.start=time.monotonic()
        self.runtimes={}
        manifest=load(HERE/'MANIFEST.json')
        archive=HERE/'inputs.zip'
        guard(digest(archive)==manifest['archive_sha256'],'archive digest')
        with ZipFile(archive) as z:
            guard(set(z.namelist())==set(manifest['members']),'archive member set')
            for name,rec in manifest['members'].items():
                dest=self.w/name
                guard(not Path(name).is_absolute() and '..' not in Path(name).parts,'archive path')
                if not (dest.is_file() and dest.stat().st_size==rec['bytes'] and digest(dest)==rec['sha256']):
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    data=z.read(name)
                    guard(sha256(data).hexdigest()==rec['sha256'],'member hash '+name)
                    dest.write_bytes(data)
        (self.w/'scratch/cs4-calibration').mkdir(exist_ok=True)
        sys.path.insert(0,str(self.code))
        self.add('archive',sha256=manifest['archive_sha256'],members=len(manifest['members']))

    def add(self,event,**record):
        self.steps.append({'stage':event,**record})
        print(event,json.dumps(record,sort_keys=True),flush=True)
        (self.work/'receipt.json').write_text(json.dumps({'audit_stages':self.steps,
                'seconds':round(time.monotonic()-self.start,3)},indent=2)+'\n')

    def name(self,tag):
        return self.out/('shared-diagonal-'+tag+'.json')

    def comp(self,tag):
        sources={'rank2':self.out/'review-projection-rank3-alt.cpp',
                 'rank3':self.problem.parent/'cs3-five/code/rank3_slice.cpp',
                 'affine':self.out/'review-projection-direct-independent.cpp',
                 'single_cover':self.code/'shared_diagonal_rank_four_cover.cpp',
                 'four_cliques':self.code/'shared_diagonal_four_cliques.cpp',
                 'pair':self.code/'shared_diagonal_pair_graph.cpp',
                 'neighbors':self.code/'shared_diagonal_nondiagonal.cpp',
                 'graph':self.code/'shared_diagonal_triple_graph.cpp',
                 'spans':self.code/'shared_diagonal_sparse_cliques.cpp',
                 'terminal':self.out/'review-projection-dd-terminal.cpp'}
        src=sources[tag]
        dest=(self.w/'scratch/cs4-review-dd-terminal') if tag=='terminal' else self.work/('bin-'+tag)
        if tag not in self.runtimes:
            subprocess.run([self.compiler,'-std=c++17','-O3',str(src),'-o',str(dest)],check=True,cwd=self.w)
            self.runtimes[tag]=dest
        return dest

    def py(self,file,*args):
        return subprocess.run([sys.executable,str(file),*map(str,args)],check=True,cwd=self.w)

    def quick(self):
        self.py(self.out/'review-projection-dd-known.py')
        data=load(self.out/'review-projection-dd-known.json')
        guard(data['exact_gaussian_amplitude_identities']==930 and
              data['orientation_count_histogram']=={'0':930} and not data['remaining'],'930 lifted candidates')
        w=self.work/'row-witnesses.npz'; rec=self.work/'row-witnesses.json'
        self.py(self.code/'shared_diagonal_terminal_witnesses.py',self.scratch/'lift-fixed-three-audit',
                '--out',rec,'--witnesses',w)
        v=load(rec);orig=load(self.name('terminal-witnesses'))
        guard(v['all_certified_disjoint_conflicts']==12906 and
              v['witness_sha256']==orig['witness_sha256'],'terminal row witnesses')
        from shared_diagonal_physical_characters import audit
        guard(audit()==load(self.name('physical-orientations')),'physical orientations')
        self.add('exact_targets_and_terminal_rows',complex_gaussian_identities=930,lift_directions_per_candidate=7,
                 final_cells=48,final_quads=4302,independently_verified_inconsistent_row_sets=12906,
                 fields=[65537,524309])

    def rank_descendants(self,all_rows=False):
        from shared_diagonal_conflict_cliques import four_test,projective_mod,rank_two
        from shared_diagonal_conflict_orbits import Canonical
        from shared_diagonal_mixed_five import direct
        from shared_diagonal_odd_cases import decode7
        codes=direct.five.physical_codes()
        orbit={tuple(r['key']):r for r in load(self.name('conflict-orbits'))['records']}
        canonical=Canonical()
        for k,r in orbit.items():
            guard(canonical.code(*r['generators'],*r['negative_bits'])==k,'symmetry key for signed two-check representative')
        guard(len(orbit)==1206 and sum(r['signed_physical_two_check_codes'] for r in orbit.values())==89451180,
              'signed orbit table coverage')
        high5=set(map(tuple,load(self.name('snapshot-pair-v3'))['active_orbit_keys']))
        high4=set(map(tuple,load(self.name('snapshot-triple-v3'))['active_orbit_keys']))
        high3=set(map(tuple,load(self.name('snapshot-quadruple-v1'))['active_orbit_keys']))
        verified=set(high5);stats={}
        for tag,level,need in [('triple',4,high4),('quadruple',3,high3)]:
            key='rank_'+('four' if level==4 else 'three')+'_descendant_probe_id'
            rows={tuple(r['key']):r[key] for r in load(self.name(tag+'-probes'))['records'] if r[key] is not None}
            guard(need<=verified|rows.keys(),'insufficient low-rank witness coverage')
            ks=sorted(need-verified)
            if not all_rows and len(ks)>12:
                ks=[ks[int(j)] for j in np.linspace(0,len(ks)-1,12,dtype=int)]
            vectors=[]
            for k in ks:
                r=orbit[k]
                v,_=decode7(*r['generators'],*r['negative_bits'])
                t=np.asarray(direct.five.three_view(v,codes[rows[k]]))
                vectors.append(t[:,0]+1j*t[:,1])
            if level==4: positive=four_test(self.comp('rank3'),np.array(vectors))
            else: positive=rank_two(self.comp('rank2'),projective_mod(np.array(vectors),257,16))
            guard(bool(np.all(positive)),'low-dimensional rank witness')
            verified.update(need)
            stats[str(level)]=len(ks)
        self.add('three_qubit_descendant_proofs',complete=all_rows,checked=stats)

    def rank_five(self,per_method=None,shard=None):
        from shared_diagonal_conflict_cliques import Screen, matrices, four_test,projective_mod,rank_two,ROOTS
        from shared_diagonal_conflict_mass import affine_degree,write_matrix
        from shared_diagonal_conflict_probes import Prover
        from shared_diagonal_mixed_five import direct
        from shared_diagonal_odd_cases import decode7
        frozen=load(self.problem/'frozen-rank-five.json')
        circuit={tuple(r['key']):r for r in load(self.name('conflict-orbits'))['records']}
        by={k:[r for r in frozen['orbits'] if r['kind']==k] for k in ('single','clique','mass')}
        result={};codes=direct.five.physical_codes()
        package_hash=load(HERE/'MANIFEST.json')['archive_sha256']
        runner_hash=digest(Path(__file__))
        for kind,items in by.items():
            sample=items if per_method is None else items[:per_method]
            if shard:sample=sample[shard[0]::shard[1]]
            if not sample:continue
            if kind=='single': prover=Prover(self.comp('rank3'),self.comp('single_cover'))
            if kind=='clique': screen=Screen(self.comp('rank2'),self.comp('rank3'),self.comp('four_cliques'))
            if kind=='mass': permutation=np.random.default_rng(frozen['seed']).permutation(len(codes))
            for ix,row in enumerate(sample):
                original=load(self.w/row['file'])
                sub=self.work/('rank-five-'+kind+'-'+str(original['schedule_id']))
                sub.mkdir(exist_ok=True)
                stamp={'archive_sha256':package_hash,'runner_sha256':runner_hash,'key':row['key'],
                       'method':kind,'input_record_sha256':digest(self.w/row['file'])}
                receipt=sub/'completed.json'
                if receipt.exists() and load(receipt)==stamp:continue
                if kind=='single':
                    rec=original['physical_signed_code_orbit'];target,order=decode7(*rec['generators'],*rec['negative_bits'])
                    lab,_=prover.ind.label_orbits(*rec['generators'],*rec['negative_bits'],target,order)
                    good=np.array(original['good_witness_code_indices'],dtype=int)
                    flags=direct.decide_slices(target,codes[good],prover.three)
                    guard(bool(np.all(flags)),'single-orbit qubit-rank tests')
                    mask=np.zeros(2048,dtype=bool);mask[np.unique(lab[(codes[good]^1).ravel()])]=True
                    guard(prover.survivor(mask[lab]) is None,'single-ray admissible five-qubit stabilizer')
                elif kind=='clique':
                    rec=original['physical_two_check_orbit']
                    # Discard any earlier derived cache as the archive is never a substitute for replay.
                    cache=sub/'three-descendants.npz'
                    if cache.exists():cache.unlink()
                    got=screen.run(rec,sub,original['rank_four_budget'],original['ray_cap'],original['leaf_cap'])
                    guard(got['certified_rank_five'] and got['matrix_sha256']==original['matrix_sha256'],
                          'five-qubit clique result or matrix')
                else:
                    rec=original['orbit'];target,_=decode7(*rec['generators'],*rec['negative_bits'])
                    stage=next(v for v in original['samples'] if v.get('whole') and not v['whole']['unsealed_nonorthogonal'])
                    p=permutation[:stage['sample']];inds,phases=matrices(codes[p])
                    vectors=np.sum(target[inds]*ROOTS[phases],axis=2)
                    distinct,back=np.unique(projective_mod(vectors,257,16),axis=0,return_inverse=True)
                    good=p[rank_two(self.comp('rank2'),distinct)[back]]
                    guard(sha256(good.astype('<i4').tobytes()).hexdigest()==stage['accepted_code_indices_sha256'],
                          'accepted five-to-three code IDs')
                    m=sub/'rebuilt.bin';write_matrix(m,target,codes[good])
                    guard(digest(m)==stage['matrix_sha256'],'five-qubit ordered pair exclusion matrix')
                    count=affine_degree(self.comp('affine'),m,1)
                    guard(count['affine_enumerated']==2423520 and not count['unsealed_nonorthogonal'],
                          'complete five-qubit ordered-degree survivor')
                guard(rec==circuit[tuple(row['key'])],'rank witness binds the intended signed seven-to-five orbit')
                pending=sub/'completed.checkpoint'
                pending.write_text(json.dumps(stamp,sort_keys=True)+'\n');pending.replace(receipt)
                if ix%20==0:print('rank-five',kind,ix+1,'/',len(sample),flush=True)
            result[kind]=len(sample)
        self.add('rank_five_from_raw_projectors',counts=result,complete=sum(result.values())==186,shard=shard)

    def tables(self):
        d=self.scratch/'lift-graphs';d.mkdir(exist_ok=True)
        cases=[('pair-v2','certified','certified-v2'),('triple-v1','triple','triple-v1'),
               ('pair-v3','certified','certified-v3'),('triple-v3','triple','triple-v3'),
               ('quadruple-v1','quadruple','quadruple-v1')]
        stats={}
        for snap,mode,name in cases:
            dest=d/(name+'.bin');meta=load(self.name('snapshot-'+snap))
            if not dest.is_file() or digest(dest)!=meta['matrix_sha256']:
                build=self.work/('build-'+snap);build.mkdir(exist_ok=True)
                self.py(self.code/'shared_diagonal_pair_graph.py',build,'--evidence',self.out,'--binary',self.comp('pair'),
                        '--mode',mode,'--snapshot',self.name('snapshot-'+snap))
                f=build/('shared-diagonal-pair-graph-'+mode+'.bin')
                guard(digest(f)==meta['matrix_sha256'],'signed conflict table '+snap)
                f.replace(dest)
            stats[snap]=[meta['orbit_key_count'],meta['all_signed_codes']]
        self.add('complete_signed_code_tables',checks_per_table=89451180,orbits=stats)

    def singleton(self):
        from shared_diagonal_mixed_five import direct
        seeds=load(self.name('projected-three'))['eligible_representatives']
        gamma_theta=np.kron([2,1+1j],[1,1,1,0])
        gg=np.asarray(seeds[2]['logical_three_qubit_amplitudes'])
        guard(np.array_equal(gg[:,0]+1j*gg[:,1],2*gamma_theta),'mixed seed phase and tensor order')
        # The two checks on CCZ and the neighboring CS are +X on each factor.
        data=np.array([1j**(2*int((j&7)==7)+int((j>>3)==3)) for j in range(32)])
        small=data[:4]+data[4:8]+data[8:12]+data[12:16]
        high=data[16:20]+data[20:24]+data[24:28]+data[28:32]
        guard(np.array_equal(np.r_[small,high],2*gamma_theta),'direct computational-basis gamma-theta postselection')
        eta,_=direct.projected_five([65541,512,1280])
        units=np.array([1j**(int((j>>1&3)==3)+int((j>>3&3)==3)) for j in range(32)])
        guard(np.array_equal(eta,eta[np.arange(32)&1]*units),'one-qubit factor and two intact CS copies')
        a,b=eta[:2];norm=int((abs(a)**2+abs(b)**2).round())
        bloch=sorted(abs(int(round(u))) for u in (2*(a.conjugate()*b).real,2*(a.conjugate()*b).imag,
                                                  abs(a)**2-abs(b)**2))
        guard([5*v for v in bloch]==[0,3*norm,4*norm],'one-qubit Clifford orbit of (2,1)')
        small=self.work/'small-targets.json'
        self.py(self.code/'shared_diagonal_small_targets.py','--out',small)
        a=load(small);b=load(self.name('small-targets'))
        for k in b:
            if k!='source_sha256':guard(a[k]==b[k],'small local rank certificate '+k)
        path=self.work/'mixed-replay.json'
        self.py(self.code/'shared_diagonal_mixed_replay.py',self.scratch/'lift-mixed-five','--ids','2','27',
                '--three',self.comp('rank2'),'--affine',self.comp('affine'),'--out',path)
        for r in load(path):
            guard(r['affine_census']['affine_enumerated']==2423520 and r['affine_census']['unsealed_all']==0,
                  'five-qubit mixed target '+str(r['seed']))
        for name,tag in [('cs4-review-rank3-alt','rank2'),('cs4-review-direct-degree','affine')]:
            dst=self.w/'scratch'/name
            if not dst.exists():os.link(self.comp(tag),dst)
            else:guard(digest(dst)==digest(self.comp(tag)),'native replay alias')
        self.py(self.out/'review-projection-theta-products.py','--prepare')
        self.py(self.out/'review-projection-theta-products.py','--id','1','--independent')
        result=load(self.out/'review-projection-theta-product-1-alt-affine.json')
        guard(result['affine_enumerated']==2423520 and result['unsealed_all']==0,'eta product')
        self.add('local_seeds_for_780_single_bans',local_states_checked=1080,
                 rank_six_five_qubit_targets=['gamma theta CS','second mixed control','eta CS CS'],
                 five_qubit_rays_per_target=2423520)

    def cover(self):
        orbit_dir=self.work/'ray-orbits'
        orbit_result=self.work/'ray-orbits.json'
        self.py(self.code/'shared_diagonal_ray_orbits.py',orbit_dir,'--out',orbit_result)
        cover=self.work/'ray-cover.npz'
        self.py(self.code/'shared_diagonal_ray_cover.py',orbit_dir,'--out',cover,'--metadata',self.work/'cover.json')
        original=self.out/'shared-diagonal-ray-cover.npz'
        with np.load(cover) as a,np.load(original) as b:
            guard(set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files),
                  'complete seven-qubit ray cover')
        self.py(self.code/'shared_diagonal_ray_filter.py','--evidence',self.out,'--mode','certified')
        info=load(self.name('ray-filter-certified'))
        guard(info['retained_rows']==28531 and info['corresponding_physical_rays']==5772223224,'four one-ray bans')
        self.add('all_seven_qubit_stabilizers',rays=load(orbit_result)['covered_ray_count'],
                 covering_representatives=319253,single_filter_representatives=28531)

    def search(self):
        self.tables()
        w=self.work/'global-search';w.mkdir(exist_ok=True)
        binary=self.comp('neighbors'); graph=self.comp('graph');spans=self.comp('spans')
        d=self.scratch/'lift-graphs'
        allg=np.load(self.out/'shared-diagonal-ray-cover.npz')['generators']
        tables=[d/(n+'.bin') for n in ('certified-v2','triple-v1','certified-v3','triple-v3','quadruple-v1')]
        p2,t2,p3,t3,q3=tables
        stage=w/'sweep';stage.mkdir(exist_ok=True)
        alias=stage/'shared-diagonal-pair-graph-certified.bin'
        if not alias.exists():os.link(p2,alias)
        shutil.copy(self.name('snapshot-pair-v2'),self.name('pair-graph-certified'))
        sweep=w/'nonbasis.json'
        self.py(self.code/'shared_diagonal_nonbasis_sweep.py',stage,'--evidence',self.out,'--binary',binary,
                '--pairs','certified','--singles','certified','--cap',3,'--shard',256,'--store',0,'--out',sweep)
        field='representatives_with_at_least_three_nonbasis_partners'
        guard(load(sweep)[field]==load(self.name('nonbasis-certified-v2'))[field],'nonbasis incidence tally')
        maximal=w/'maximal.json'
        self.py(self.code/'shared_diagonal_maximal_profile.py',w/'firsts','--evidence',self.out,'--sweep',sweep,
                '--matrix',p2,'--binary',binary,'--out',maximal)
        first=load(maximal)['eligible_cover_indices']
        guard(first==load(self.name('maximal-certified-v2'))['eligible_cover_indices'],'all 94 firsts')
        singles=w/'singles.bin';inp=w/'first.bin'
        singles.write_bytes(np.load(self.out/'shared-diagonal-ray-filter-certified.npz')['single_bans'].astype('u1').tobytes())
        inp.write_bytes(b''.join(struct.pack('<I7H',j,*allg[j]) for j in first))
        nexts=w/'second-rays.jsonl'
        subprocess.run([binary,p2,singles,inp,nexts,'250000','250000','second'],check=True,cwd=self.w)
        twos=w/'two-anchors.json'
        self.py(self.code/'shared_diagonal_second_orbits.py',w/'second-orbits','--second',nexts,'--cover',
                self.out/'shared-diagonal-ray-cover.npz','--out',twos)
        init=load(twos)
        guard(init['records']==load(self.name('two-anchors-v2'))['records'],'all 2549 second orbits')
        ordered=[(a['first'],b['basis']) for a in init['records'] for b in a['representatives']]
        ab=w/'two.bin'
        ab.write_bytes(b''.join(struct.pack('<I14H',idx,*allg[a],*b) for idx,(a,b) in enumerate(ordered)))
        thirds=w/'third-rays.jsonl'
        subprocess.run([binary,p2,singles,ab,thirds,'10000','10000','two',t2],check=True,cwd=self.w)
        # Native neighbor order is canonical in the affine RREF dictionary.
        for actual,prior in zip(map(json.loads,thirds.open()),map(json.loads,(d/'v2-third-rays.jsonl').open()),strict=True):
            for k in ('cover_index','nonbasis_partners','capped','examples'):guard(actual[k]==prior[k],'third ray pool')
        cover=self.out/'shared-diagonal-ray-cover.npz'
        def solve(fold,src,pt,tt,cap):
            result=w/(fold+'.json')
            self.py(self.code/'shared_diagonal_fixed_two_solve.py',w/fold,'--firsts',twos,'--cover',cover,
                    '--neighbors',src,'--pair-table',pt,'--triple-table',tt,'--builder',graph,'--solver',spans,
                    '--max-neighbors',3000,'--clique-cap',cap,'--out',result)
            return result
        solved=solve('fixed-two',thirds,p2,t2,8000000)
        final=load(solved)
        guard(final['counts']==load(self.name('fixed-two-v2'))['counts'] and final['sum_modular_hits']==930,
              'exhausted two-ray cells')
        for cell in sorted((w/'fixed-two').glob('anchor-*.json')):
            r=load(cell);prior=load(self.scratch/'lift-fixed-two-v2'/cell.name)
            guard(r['modular_hits']==prior['modular_hits'] and r['category']==prior['category'],'two-ray leaves '+cell.name)
        physical=w/'physical.json'; filtered=w/'physical-thirds.jsonl'
        self.py(self.code/'shared_diagonal_physical_frontier.py',w/'physical-frontier','--previous',solved,
                '--firsts',twos,'--cover',cover,'--singles',singles,'--pairs',p3,'--triples',t3,'--native',binary,
                '--out',physical,'--filtered',filtered)
        guard(load(physical)['records']==load(self.name('fixed-two-physical-v3'))['records'],
              'physical pair orientations and filtered third pools')
        guard(digest(filtered)==digest(d/'v3-physical-third.jsonl'),'every physically retained third ray')
        rem=solve('fixed-two-physical',filtered,p3,t3,100000000)
        guard(load(rem)['not_closed_indices']==[191,1433] and not load(rem)['sum_modular_hits'],'two final pair cells')
        final3=w/'fixed-three.json'
        self.py(self.code/'shared_diagonal_fixed_three.py',w/'fixed-three','--firsts',twos,'--cover',cover,
                '--remaining',rem,'--neighbors',filtered,'--pairs',p3,'--triples',t3,'--quadruples',q3,
                '--builder',graph,'--solver',spans,'--max-neighbors',5000,'--clique-cap',50000000,
                '--archive-inputs','--out',final3)
        result=load(final3)
        guard(result['third_orbits_processed']==48 and not result['not_closed'] and not result['all_modular_six_term_hits'],
              'complete three-ray cells')
        self.py(self.code/'shared_diagonal_terminal_witnesses.py',w/'fixed-three','--out',w/'terminal-witnesses.json',
                '--witnesses',w/'terminal-witnesses.npz')
        self.add('search_from_frozen_rank_keys',nonbasis_anchor_classes=28531,largest_firsts=94,second_rays=224323,
                 second_orbits=2549,complex_decompositions_that_fail_lift=930,terminal_third_orbits=48)

    def independent_terminal(self):
        self.tables()
        self.comp('terminal')
        for j in (191,1433):
            self.py(self.out/'review-projection-dd-terminal.py',j)
            row=load(self.out/f'review-projection-dd-terminal-{j}.json')
            guard(row['minimum_unmatched_coordinates']==38 and row['total_possible_modular_supports']==0
                  and not row['fourth_character_used'],'alternate final graph')
        self.add('independent_terminal_planes',initial_thirds_per_pair=25863,field=65521,
                 physical_fourth_character_used=False,total_remaining=0)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['quick','full','rank-sample','rank-all','tables','single','cover','search','terminal'],
                   required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--compiler',default=os.environ.get('CXX','c++'))
    p.add_argument('--rank-shard',nargs=2,type=int,metavar=('INDEX','COUNT'))
    o=p.parse_args()
    if not __debug__:raise RuntimeError('run with normal Python assertions enabled')
    if o.rank_shard:
        guard(o.mode=='rank-all' and 0<=o.rank_shard[0]<o.rank_shard[1],'use --rank-shard INDEX COUNT with rank-all')
    r=Replay(o.work,o.compiler)
    if o.mode in ('quick','full'):r.quick()
    if o.mode in ('quick','rank-sample','rank-all','full'):r.rank_descendants(o.mode in ('rank-all','full'))
    if o.mode in ('rank-sample','rank-all','full'):r.rank_five(1 if o.mode=='rank-sample' else None,o.rank_shard)
    if o.mode in ('single','full'):r.singleton()
    if o.mode in ('cover','full'):r.cover()
    if o.mode=='tables':r.tables()
    if o.mode in ('search','full'):r.search()
    if o.mode in ('terminal','full'):r.independent_terminal()
    r.add('completed_mode',mode=o.mode)


if __name__=='__main__':
    main()
