"""Combine independently run rank-all shards, checking every frozen orbit/proof binding."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from zipfile import ZipFile


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('work',nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    home=Path(__file__).resolve().parent
    manifest=json.loads((home/'MANIFEST.json').read_text())
    via=sha256((home/'verify.py').read_bytes()).hexdigest()
    with ZipFile(home/'inputs.zip') as z:
        data=z.read('research/problems/cs4-eight/frozen-rank-five.json')
    refs={tuple(r['key']):r for r in json.loads(data)['orbits']}
    seen={};summary=[]
    for path in args.work:
        d=path/'replay'
        receipt=json.loads((d/'receipt.json').read_text())
        s=receipt['audit_stages']
        if s[-1]!={'stage':'completed_mode','mode':'rank-all'} or s[0]['sha256']!=manifest['archive_sha256']:
            raise ValueError('incomplete or incorrectly bound rank-all receipt in '+str(path))
        counts=Counter()
        for f in sorted(d.glob('rank-five-*/completed.json')):
            bits=json.loads(f.read_text());k=tuple(bits['key'])
            ref=refs[k];method=ref['kind'];counts[method]+=1
            expected={'archive_sha256':manifest['archive_sha256'],'runner_sha256':via,'key':list(k),'method':method,
                      'input_record_sha256':manifest['members'][ref['file']]['sha256']}
            if bits!=expected or k in seen:raise ValueError('repeated or incorrect rank-five certificate '+str(k))
            seen[k]=bits
        stage=next(a for a in s if a['stage']=='rank_five_from_raw_projectors')
        if counts!=stage['counts']:raise ValueError('shard count mismatch')
        summary.append({'shard':stage.get('shard'),'counts':dict(counts),'seconds':receipt['seconds']})
    if seen.keys()!=refs.keys():raise ValueError('the supplied shards do not jointly cover all 186 targets')
    result={'certified_five_qubit_targets':len(seen),'archive_sha256':manifest['archive_sha256'],'verifier_sha256':via,
            'proof_methods':dict(Counter(v['method'] for v in seen.values())),'shards':summary,
            'checked_rank_five_bindings':[seen[k] for k in sorted(seen)]}
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(len(seen),result['proof_methods'])


if __name__=='__main__':
    main()
