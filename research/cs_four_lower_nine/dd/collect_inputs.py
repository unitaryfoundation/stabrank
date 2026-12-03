"""Freeze DD sources and data. Used only to rebuild the distributed archive in the research tree."""

import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
TOP = ROOT / 'research/problems/cs4-eight'
OUT = TOP / 'out'
SCRATCH = ROOT / 'scratch/cs4-reading'


def digest(data):
    return sha256(data).hexdigest()


def read(name):
    return json.loads((OUT / ('shared-diagonal-' + name + '.json')).read_text())


def python_sources():
    starts = ('ray_orbits ray_cover ray_filter nonbasis_sweep maximal_profile second_orbits '
              'fixed_two_solve physical_frontier fixed_three terminal_witnesses pair_graph '
              'conflict_mass conflict_probes conflict_cliques triple_probes mixed_replay small_targets')
    queue = [TOP/'code'/('shared_diagonal_'+n+'.py') for n in starts.split()]
    queue.extend(OUT/n for n in ('review-projection-dd-known.py','review-projection-dd-terminal.py','review-projection-theta-products.py'))
    done=set()
    while queue:
        f=queue.pop()
        if f in done: continue
        done.add(f)
        source=f.read_text()
        names=set(re.findall(r"""['"]([\w.\-]+\.py)['"]""",source))
        for n in ast.walk(ast.parse(source)):
            if isinstance(n,ast.ImportFrom) and n.module: names.add(n.module+'.py')
            elif isinstance(n,ast.Import): names.update(a.name+'.py' for a in n.names)
        for name in names:
            choices = [p/name for p in (f.parent,TOP/'code',OUT)]
            q=next((p for p in choices if p.is_file()),None)
            if q: queue.append(q)
    return done


def main():
    files={}
    def keep(f): files[str(f.relative_to(ROOT))] = f
    def virtual(f,data): files[str(f.relative_to(ROOT))]=json.dumps(data,sort_keys=True,separators=(',',':')).encode()+b'\n'
    for f in python_sources(): keep(f)
    for name in ('pair_graph triple_graph sparse_cliques nondiagonal rank_four_cover four_cliques').split():
        keep(TOP/'code'/('shared_diagonal_'+name+'.cpp'))
    for name in ('review-projection-dd-terminal.cpp','review-projection-rank3-alt.cpp','review-projection-direct-independent.cpp'):
        keep(OUT/name)
    prior=TOP.parent/'cs3-five'
    for f in ('code/copy_product/double_classes.py','code/copy_product/span_fusion.py',
              'code/rank3_slice.cpp','code/pauli_branches/find_three.cpp','acceptance/reports/double_classes.json'):
        keep(prior/f)
    for n in ('global.md','lifts.md','small-targets.md','small-targets.json','projected-three.json','mixed-replay.json',
              'conflict-orbits.json','pair-frontier.json','component-data.npz','pauli-frontier.json','ray-orbits.json',
              'ray-cover.json','ray-cover.npz','ray-filter-certified.npz','ray-filter-certified.json',
              'nonbasis-certified-v2.json','maximal-certified-v2.json','two-anchors-v2.json','fixed-two-v2.json',
              'fixed-two-identities-v2.json','fixed-two-physical-v3.json','fixed-two-remains-v3.json','fixed-three-v3.json',
              'physical-orientations.json','terminal-witnesses.json','terminal-witnesses.npz',
              'snapshot-pair-v2.json','snapshot-pair-v3.json','snapshot-triple-v1.json','snapshot-triple-v3.json',
              'snapshot-quadruple-v1.json','triple-probes.json','quadruple-probes.json','conflict-probes.json',
              'conflict-cliques.json','conflict-resolved.json'):
        keep(OUT/('shared-diagonal-'+n))
    for n in ('review-projection-dd-known.json','review-projection-dd-terminal-191.json',
              'review-projection-dd-terminal-1433.json','review-projection-theta-product-1.json',
              'review-projection-theta-product-1-alt-affine.json','review-projection-theta-product-1-alt-good.npz',
              'review-projection-five-prefix-wtheta1alt.bin','review-projection-theta-product-1-good.npz',
              'review-projection-direct-seeds-670393.json','review-projection-weight-four-residual-orbits.json',
              'review-projection-all-residual-orbits.json'):
        keep(OUT/n)
    for sub,pattern in [('lift-ray-orbits','*.npz'),('lift-fixed-two-v2','anchor-*.json'),
                        ('lift-fixed-two-physical-v3','anchor-*.json'),('lift-fixed-three-v3','*.json'),
                        ('lift-fixed-three-audit','anchor-*.npz')]:
        for f in (SCRATCH/sub).glob(pattern): keep(f)
    for n in ('v2-second-rays.jsonl','v2-third-rays.jsonl','v3-physical-third.jsonl'):
        keep(SCRATCH/'lift-graphs'/n)
    for j in (2,27):
        keep(SCRATCH/f'lift-mixed-five/seed-{j}'/'certified-representatives.npz')

    need=set(map(tuple,read('snapshot-pair-v3')['active_orbit_keys']))
    remaining=set(need)
    rows=[]
    for f in sorted((SCRATCH/'lift-conflict-probes').glob('candidate-*.json')):
        rec=json.loads(f.read_text()); k=tuple(rec['physical_signed_code_orbit']['key'])
        if k in remaining and rec['certified_rank_five']:
            keep(f);rows.append(dict(kind='single',key=k,file=str(f.relative_to(ROOT))));remaining.remove(k)
    for rec in read('conflict-cliques')['rows']:
        k=tuple(rec['physical_two_check_orbit']['key'])
        if k in remaining and rec['certified_rank_five']:
            d=SCRATCH/'lift-conflict-cliques'/('candidate-%04d'%rec['schedule_id'])
            for name,field in [('four-cliques.bin','matrix_sha256'),('three-descendants.npz','table_sha256')]:
                f=d/name;keep(f);assert digest(f.read_bytes())==rec[field]
            f=d/'result.json';keep(f);rows.append(dict(kind='clique',key=k,file=str(f.relative_to(ROOT))));remaining.remove(k)
    mass=read('conflict-mass')
    subset=[]
    for rec in mass['records']:
        k=tuple(rec['orbit']['key'])
        if k in remaining and rec['certified_rank_five']:
            d=SCRATCH/'lift-conflict-mass'/('candidate-%04d'%rec['schedule_id'])
            f=d/'pair-exclusions.bin';keep(f);stage=next(s for s in rec['samples'] if s.get('whole') and s['whole']['unsealed_nonorthogonal']==0)
            assert stage['whole']['affine_enumerated']==2423520 and digest(f.read_bytes())==stage['matrix_sha256']
            f=d/'result.json';keep(f);subset.append(rec)
            rows.append(dict(kind='mass',key=k,file=str(f.relative_to(ROOT))));remaining.remove(k)
    assert not remaining and len(rows)==186
    virtual(OUT/'shared-diagonal-conflict-mass.json',dict(seed=mass['seed'],records=subset))
    virtual(TOP/'frozen-rank-five.json',dict(orbits=sorted(rows,key=lambda r:r['key']),seed=mass['seed']))
    manifest={}
    bundle=HERE/'inputs.zip'
    pending=HERE/'inputs.building.zip'
    with ZipFile(pending,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name,value in sorted(files.items()):
            data=value.read_bytes() if isinstance(value,Path) else value
            info=ZipInfo(name,(2026,12,2,0,0,0));info.compress_type=ZIP_DEFLATED;info.external_attr=0o644<<16
            z.writestr(info,data)
            manifest[name]={'bytes':len(data),'sha256':digest(data)}
    pending.replace(bundle)
    dest={'archive':'inputs.zip','archive_sha256':digest(bundle.read_bytes()),'members':manifest,
          'rank_five_proof_methods':dict(Counter(r['kind'] for r in rows))}
    tmp=HERE/'MANIFEST.building.json'
    tmp.write_text(json.dumps(dest,indent=2,sort_keys=True)+'\n');tmp.replace(HERE/'MANIFEST.json')
    print(len(files),bundle.stat().st_size,dest['archive_sha256'],dest['rank_five_proof_methods'])


if __name__=='__main__':
    main()
