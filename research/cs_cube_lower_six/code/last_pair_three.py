"""Deterministically replay or discover three-qubit exclusions for candidate coefficients."""
import argparse
import json
from math import lcm
from pathlib import Path
import random
import subprocess

import numpy as np

from last_pair_certificate import verify
from last_pair_lines import contract, hyperplanes, propose


def modular_checks(exe,targets):
    lines=[str(len(targets))]
    for target in targets:
        lines.append(' '.join(f'{int(z.real)} {int(z.imag)}' for z in target))
    process=subprocess.run([str(exe.resolve())],input='\n'.join(lines)+'\n',text=True,
                           capture_output=True,check=True)
    out=list(map(int,process.stdout.split()))
    assert len(out)==len(targets) and all(x in (0,1) for x in out)
    return out


def controls(exe):
    rays=np.eye(8,dtype=complex)
    # Last vector is an independently certified rank-four 2-qubit vector tensored with |0>.
    hard=np.array([8+1j,-8-2j,-4-6j,-2-8j,0,0,0,0],dtype=complex)
    assert modular_checks(exe,[rays[0],rays[0]+2j*rays[1],rays[0]+2j*rays[1]+3*rays[2],hard])==[1,1,1,0]


def screen(exe,record,pairs):
    columns=contract(record,3)
    targets=[]
    for c,d in pairs:
        den=lcm(c[2],d[2])
        alpha=(c[0]+1j*c[1])*(den//c[2])
        beta=(d[0]+1j*d[1])*(den//d[2])
        assert (den+abs(alpha.real)+abs(alpha.imag)+abs(beta.real)+abs(beta.imag))*np.max(abs(columns.real)+abs(columns.imag))<2**49
        targets.append(den*columns[:,0]-alpha*columns[:,1]-beta*columns[:,2])
    results=modular_checks(exe,targets)
    return [pair for pair,has_span in zip(pairs,results) if has_span]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--two',type=Path,required=True)
    ap.add_argument('--checker',type=Path,required=True)
    ap.add_argument('--verify',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--budget',type=int,default=300)
    args=ap.parse_args()
    controls(args.checker)
    pairs=verify(hyperplanes(),json.loads(args.two.read_text()))
    res={'initial':len(pairs),'cuts':[]}
    if args.verify:
        expected=json.loads(args.verify.read_text())
        assert len(pairs)==expected['initial']
        for rec in expected['cuts']:
            pairs=screen(args.checker,rec,pairs)
            assert len(pairs)==rec['survivors']
        assert json.loads(json.dumps(pairs))==expected['remaining']
        print('three-qubit replay, remaining',len(pairs))
    else:
        rng=random.Random(193180)
        for trial in range(1,args.budget+1):
            rec=propose(rng,1)
            rec.pop('pauli');rec.pop('annihilate');rec['outcome']%=8
            after=screen(args.checker,rec,pairs)
            if len(after)<len(pairs):
                rec['trial']=trial;rec['survivors']=len(after)
                res['cuts'].append(rec)
                print('three-qubit trial',trial,'pairs',len(after),flush=True)
                pairs=after
            if not pairs:break
        res['remaining']=pairs
        args.out.write_text(json.dumps(res,indent=1)+'\n')
