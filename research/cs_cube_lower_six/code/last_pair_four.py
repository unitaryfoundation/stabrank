"""Find and replay an exhaustive four-qubit obstruction for each fixed residual."""
import argparse
import json
from math import lcm
from pathlib import Path
import random
import subprocess
import tempfile

from double_pauli.decode import primitive
from last_pair_lines import contract, propose


def reduced(pair,rec):
    c,d=pair
    n=lcm(c[2],d[2])
    a=(c[0]+1j*c[1])*(n//c[2]); b=(d[0]+1j*d[1])*(n//d[2])
    cols=contract(rec,4)
    assert (n+abs(a.real)+abs(a.imag)+abs(b.real)+abs(b.imag))*max(abs(z.real)+abs(z.imag) for z in cols.ravel())<2**49
    v=n*cols[:,0]-a*cols[:,1]-b*cols[:,2]
    _,rows=primitive([(int(z.real),int(z.imag)) for z in v])
    return [list(x) for x in rows]


def check(exe,rows,work):
    bound=max(a*a+b*b for a,b in rows)
    if not 0<bound<256:return None
    p=work/'logical.txt'
    p.write_text(''.join(f'{a} {b}\n' for a,b in rows))
    result=subprocess.run([str(exe.resolve()),str(p)],text=True,capture_output=True,check=True)
    if result.stdout.startswith('rank >=4\n'):
        assert 'all_pairs 674160840' in result.stdout and 'actual_triples 0' in result.stdout
        return result.stdout
    assert result.stdout.splitlines()[0] in ('rank 1','rank 2','rank 3')
    return None


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--three',type=Path,required=True)
    ap.add_argument('--checker',type=Path,required=True)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--verify',type=Path)
    ap.add_argument('--budget',type=int,default=100)
    args=ap.parse_args()
    pairs=json.loads(args.three.read_text())['remaining']
    rng=random.Random(559082)
    with tempfile.TemporaryDirectory() as w:
        work=Path(w)
        if args.verify:
            data=json.loads(args.verify.read_text())
            assert len(data)==len(pairs) and sorted(entry['pair'] for entry in data)==sorted(pairs)
            for entry in data:
                rows=reduced(entry['pair'],entry['map'])
                assert rows==entry['logical'] and check(args.checker,rows,work)
            print('four-qubit sieve, all',len(pairs),'excluded')
        else:
            data=[]
            for j,pair in enumerate(pairs):
                for trial in range(1,args.budget+1):
                    rec=propose(rng,1)
                    rec.pop('pauli');rec.pop('annihilate');rec['outcome']%=4
                    rows=reduced(pair,rec)
                    stdout=check(args.checker,rows,work)
                    if stdout:
                        data.append(dict(pair=pair,trial=trial,map=rec,logical=rows,checker_stdout=stdout))
                        print('four-qubit obstruction',j+1,'of',len(pairs),'trial',trial,flush=True)
                        args.out.write_text(json.dumps(data,indent=1)+'\n')
                        break
                else:
                    print('unresolved pair',pair,flush=True)
